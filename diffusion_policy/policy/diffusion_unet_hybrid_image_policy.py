from typing import Dict
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, reduce
# from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from diffusers.schedulers.scheduling_ddim import DDIMScheduler

from diffusion_policy.model.common.normalizer import LinearNormalizer
from diffusion_policy.policy.base_image_policy import BaseImagePolicy
from diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D
from diffusion_policy.model.diffusion.mask_generator import LowdimMaskGenerator
from diffusion_policy.common.robomimic_config_util import get_robomimic_config
from robomimic.algo import algo_factory
from robomimic.algo.algo import PolicyAlgo
import robomimic.utils.obs_utils as ObsUtils
import robomimic.models.base_nets as rmbn
import diffusion_policy.model.vision.crop_randomizer as dmvc
from diffusion_policy.common.pytorch_util import dict_apply, replace_submodules


class ScoreNetwork(nn.Module):
    """
    一个简单的前馈网络，用于计算状态-动作对的相似度分数。
    用于InfoNCE损失。
    """
    def __init__(self, obs_feature_dim: int, action_dim: int, hidden_dim: int = 256):
        """
        Args:
            obs_feature_dim (int): 状态表征z的维度
            action_dim (int): 动作a的维度 (可能是扁平化的轨迹)
            hidden_dim (int): 隐藏层维度
        """
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(obs_feature_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, obs_features: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """
        Args:
            obs_features (torch.Tensor): 形状 (B, D_obs)
            actions (torch.Tensor): 形状 (B, D_act)

        Returns:
            torch.Tensor: 相似度分数, 形状 (B, 1)
        """
        # 将状态和动作拼接作为输入
        x = torch.cat([obs_features, actions], dim=-1)
        return self.mlp(x)


class DiffusionUnetHybridImagePolicy(BaseImagePolicy):
    def __init__(self, 
            shape_meta: dict,
            noise_scheduler: DDIMScheduler,
            horizon, 
            n_action_steps, 
            n_obs_steps,
            num_inference_steps=None,
            obs_as_global_cond=True,
            crop_shape=(76, 76),
            diffusion_step_embed_dim=256,
            down_dims=(256,512,1024),
            kernel_size=5,
            n_groups=8,
            cond_predict_scale=True,
            obs_encoder_group_norm=False,
            eval_fixed_crop=False,
            # =========== 新增参数 ===========
            mi_loss_weight=0.05,  # 互信息损失的权重 lambda
            mi_temperature=0.5,  # InfoNCE损失的温度 tau
            mi_hidden_dim=256,   # ScoreNetwork的隐藏层维度
            # =========== 新增PDP相关参数 ===========
            prior_policy: nn.Module = None,  # 接收预训练的策略模型
            prior_noise_std: float = 0.1,    # 添加到先验输出的噪声标准差
            prior_n_obs_steps: int = 1,
            prior_is_relative: bool = True,
            # ==============================
            # parameters passed to step
            **kwargs):
        super().__init__()

        # parse shape_meta
        action_shape = shape_meta['action']['shape']
        assert len(action_shape) == 1
        action_dim = action_shape[0]
        obs_shape_meta = shape_meta['obs']
        obs_config = {
            'low_dim': [],
            'rgb': [],
            'depth': [],
            'scan': []
        }
        obs_key_shapes = dict()
        for key, attr in obs_shape_meta.items():
            shape = attr['shape']
            obs_key_shapes[key] = list(shape)

            type = attr.get('type', 'low_dim')
            if type == 'rgb':
                obs_config['rgb'].append(key)
            elif type == 'low_dim':
                obs_config['low_dim'].append(key)
            else:
                raise RuntimeError(f"Unsupported obs type: {type}")

        # get raw robomimic config
        config = get_robomimic_config(
            algo_name='bc_rnn',
            hdf5_type='image',
            task_name='square',
            dataset_type='ph')
        
        with config.unlocked():
            # set config with shape_meta
            config.observation.modalities.obs = obs_config

            if crop_shape is None:
                for key, modality in config.observation.encoder.items():
                    if modality.obs_randomizer_class == 'CropRandomizer':
                        modality['obs_randomizer_class'] = None
            else:
                # set random crop parameter
                ch, cw = crop_shape
                for key, modality in config.observation.encoder.items():
                    if modality.obs_randomizer_class == 'CropRandomizer':
                        modality.obs_randomizer_kwargs.crop_height = ch
                        modality.obs_randomizer_kwargs.crop_width = cw

        # init global state
        ObsUtils.initialize_obs_utils_with_config(config)

        # load model
        policy: PolicyAlgo = algo_factory(
                algo_name=config.algo_name,
                config=config,
                obs_key_shapes=obs_key_shapes,
                ac_dim=action_dim,
                device='cpu',
            )

        obs_encoder = policy.nets['policy'].nets['encoder'].nets['obs']
        
        if obs_encoder_group_norm:
            # replace batch norm with group norm
            replace_submodules(
                root_module=obs_encoder,
                predicate=lambda x: isinstance(x, nn.BatchNorm2d),
                func=lambda x: nn.GroupNorm(
                    num_groups=x.num_features//16, 
                    num_channels=x.num_features)
            )
            # obs_encoder.obs_nets['agentview_image'].nets[0].nets
        
        # obs_encoder.obs_randomizers['agentview_image']
        if eval_fixed_crop:
            replace_submodules(
                root_module=obs_encoder,
                predicate=lambda x: isinstance(x, rmbn.CropRandomizer),
                func=lambda x: dmvc.CropRandomizer(
                    input_shape=x.input_shape,
                    crop_height=x.crop_height,
                    crop_width=x.crop_width,
                    num_crops=x.num_crops,
                    pos_enc=x.pos_enc
                )
            )

        # create diffusion model
        obs_feature_dim = obs_encoder.output_shape()[0]
        input_dim = action_dim + obs_feature_dim
        global_cond_dim = None
        if obs_as_global_cond:
            input_dim = action_dim
            global_cond_dim = obs_feature_dim * n_obs_steps

        model = ConditionalUnet1D(
            input_dim=input_dim,
            local_cond_dim=None,
            global_cond_dim=global_cond_dim,
            diffusion_step_embed_dim=diffusion_step_embed_dim,
            down_dims=down_dims,
            kernel_size=kernel_size,
            n_groups=n_groups,
            cond_predict_scale=cond_predict_scale
        )

        self.obs_encoder = obs_encoder
        self.model = model
        self.noise_scheduler = noise_scheduler
        self.mask_generator = LowdimMaskGenerator(
            action_dim=action_dim,
            obs_dim=0 if obs_as_global_cond else obs_feature_dim,
            max_n_obs_steps=n_obs_steps,
            fix_obs_steps=True,
            action_visible=False
        )
        self.normalizer = LinearNormalizer()
        self.horizon = horizon
        self.obs_feature_dim = obs_feature_dim
        self.action_dim = action_dim
        self.n_action_steps = n_action_steps
        self.n_obs_steps = n_obs_steps
        self.obs_as_global_cond = obs_as_global_cond
        self.kwargs = kwargs

        # =========== 新增初始化代码 ===========
        # 创建互信息评分网络
        # 注意：InfoNCE通常将整个动作轨迹视为一个实体
        # 因此，这里的action_dim是 轨迹长度 * 单步动作维度
        flat_action_dim = self.horizon * self.action_dim
        self.mi_estimator = ScoreNetwork(
            obs_feature_dim=self.obs_feature_dim * self.n_obs_steps, # 将所有观测帧的特征拼接
            action_dim=flat_action_dim,
            hidden_dim=mi_hidden_dim
        )
        # 存储超参数
        self.mi_loss_weight = mi_loss_weight
        self.mi_temperature = mi_temperature
        self.info_nce_loss = nn.CrossEntropyLoss()
        # =====================================

        # =========== 新增PDP初始化代码 ===========
        self.prior_policy = prior_policy
        if self.prior_policy is not None:
            # 确保先验模型处于评估模式，不进行训练或梯度计算
            self.prior_policy.eval()
            print("PDP mode enabled: Using a prior policy to guide diffusion.")
        
        self.prior_noise_std = prior_noise_std
        self.prior_n_obs_steps = prior_n_obs_steps
        self.prior_is_relative = prior_is_relative
        # =========================================

        if num_inference_steps is None:
            num_inference_steps = noise_scheduler.config.num_train_timesteps
        self.num_inference_steps = num_inference_steps

        print("Diffusion params: %e" % sum(p.numel() for p in self.model.parameters()))
        print("Vision params: %e" % sum(p.numel() for p in self.obs_encoder.parameters()))
    
    # ========= inference  ============
    def conditional_sample(self, 
            condition_data, condition_mask,
            local_cond=None, global_cond=None,
            generator=None,
             # =========== 新增参数 ===========
            initial_trajectory=None,
            # =================================
            # keyword arguments to scheduler.step
            **kwargs
            ):
        model = self.model
        scheduler = self.noise_scheduler

        # trajectory = torch.randn(
        #     size=condition_data.shape, 
        #     dtype=condition_data.dtype,
        #     device=condition_data.device,
        #     generator=generator)

        # =========== MODIFIED LOGIC ===========
        if initial_trajectory is None:
            # 原有行为: 从纯高斯噪声开始
            trajectory = torch.randn(
                size=condition_data.shape,
                dtype=condition_data.dtype,
                device=condition_data.device,
                generator=generator)
        else:
            # 新行为: 从提供的初始轨迹开始
            # 确保形状匹配
            assert initial_trajectory.shape == condition_data.shape
            trajectory = initial_trajectory
            # print
            print('========已使用先验初始轨迹替换随机噪声========')
        # ======================================
    
        # set step values
        scheduler.set_timesteps(self.num_inference_steps)

        for t in scheduler.timesteps:
            # 1. apply conditioning
            trajectory[condition_mask] = condition_data[condition_mask]

            # 2. predict model output
            model_output = model(trajectory, t, 
                local_cond=local_cond, global_cond=global_cond)

            # 3. compute previous image: x_t -> x_t-1
            trajectory = scheduler.step(
                model_output, t, trajectory, 
                generator=generator,
                **kwargs
                ).prev_sample
        
        # finally make sure conditioning is enforced
        trajectory[condition_mask] = condition_data[condition_mask]        

        return trajectory


    def predict_action(self, obs_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        obs_dict: must include "obs" key
        result: must include "action" key
        """
        assert 'past_action' not in obs_dict # not implemented yet
        # normalize input
        nobs = self.normalizer.normalize(obs_dict)
        value = next(iter(nobs.values()))
        B, To = value.shape[:2]
        T = self.horizon
        Da = self.action_dim
        Do = self.obs_feature_dim
        To = self.n_obs_steps

        # build input
        device = self.device
        dtype = self.dtype

        # handle different ways of passing observation
        local_cond = None
        global_cond = None
        if self.obs_as_global_cond:
            # condition through global feature
            this_nobs = dict_apply(nobs, lambda x: x[:,:To,...].reshape(-1,*x.shape[2:]))
            nobs_features = self.obs_encoder(this_nobs)
            # reshape back to B, Do
            global_cond = nobs_features.reshape(B, -1)
            # empty data for action
            cond_data = torch.zeros(size=(B, T, Da), device=device, dtype=dtype)
            cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)
        else:
            # condition through impainting
            this_nobs = dict_apply(nobs, lambda x: x[:,:To,...].reshape(-1,*x.shape[2:]))
            nobs_features = self.obs_encoder(this_nobs)
            # reshape back to B, To, Do
            nobs_features = nobs_features.reshape(B, To, -1)
            cond_data = torch.zeros(size=(B, T, Da+Do), device=device, dtype=dtype)
            cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)
            cond_data[:,:To,Da:] = nobs_features
            cond_mask[:,:To,Da:] = True

        # ============== PDP MODIFICATION START ==============
        initial_trajectory = None
        # if self.prior_policy is not None:
        #     # 1. 使用先验策略生成归一化的动作序列 (prior_nactions)
        #     with torch.no_grad():
        #         prior_result = self.prior_policy.predict_action(nobs)
        #     # 假设先验模型返回的字典中包含 'action'，且已经是归一化后的
        #     # 如果不是，您可能需要在这里 normalizer['action'].normalize(...)
        #     prior_nactions = prior_result['action_na'] if 'action_na' in prior_result else self.normalizer['action'].normalize(prior_result['action'])
            
        #     # 2. 创建一个完整的初始轨迹（可能包含obs部分）
        #     #    并用“先验动作 + 噪声”填充动作部分
        #     full_trajectory_shape = (B, T, cond_data.shape[-1])
        #     initial_trajectory = torch.randn(
        #         size=full_trajectory_shape, device=device, dtype=dtype)
            
        #     # 3. 将带噪的先验动作放入轨迹的动作维度部分
        #     noise = torch.randn_like(prior_nactions) * self.prior_noise_std
        #     initial_trajectory[..., :Da] = prior_nactions + noise
        # # ============== PDP MODIFICATION END ==============
        # if self.prior_policy is not None:
        #     # 1. 获取先验模型的 horizon (可能需要从其配置中读取)
        #     # 假设 self.prior_policy.horizon 存在
        #     prior_horizon = self.prior_policy.horizon # 这会是 2

        #     # 2. 调用先验模型
        #     with torch.no_grad():
        #         prior_result = self.prior_policy.predict_action(nobs)
            
        #     # 假设IBC模型返回的是未归一化的相对动作
        #     prior_relative_actions = prior_result['action'] # Shape: [B, H_prior, Da]
        #     # =================== 核心转换逻辑开始 ===================
        #     # 2. 获取当前绝对状态作为转换基准
        #     # 我们需要原始观测中的机器人状态，取观测序列的最后一个时间步
        #     # 假设'robot_state'的前Da维是我们的目标状态（例如末端执行器位置）
        #     if 'robot_state' not in obs_dict:
        #         raise ValueError("`robot_state` key is required in obs_dict for relative-to-absolute action conversion.")
            
        #     # current_ee_state shape: [B, Da]
        #     current_ee_state = obs_dict['robot_state'][:, -1, :Da]
            
        #     # 3. 将相对动作序列转换为绝对动作序列
        #     # 使用cumsum计算累积位移
        #     # cumsum_relative_actions shape: [B, H_prior, Da]
        #     cumsum_relative_actions = torch.cumsum(prior_relative_actions, dim=1)
            
        #     # 将当前状态广播并加到累积位移上
        #     # prior_absolute_actions shape: [B, H_prior, Da]
        #     prior_absolute_actions = current_ee_state.unsqueeze(1) + cumsum_relative_actions
        #     # =================== 核心转换逻辑结束 ===================

        #     # (可选，但推荐) 处理 horizon 不匹配的情况 (填充)
        #     prior_horizon = prior_absolute_actions.shape[1]
        #     if prior_horizon < self.horizon:
        #         # 使用 "重复最后一个动作" 策略填充
        #         last_action = prior_absolute_actions[:, -1:, :]
        #         padding = last_action.expand(-1, self.horizon - prior_horizon, -1)
        #         prior_absolute_actions = torch.cat([prior_absolute_actions, padding], dim=1)
        #     elif prior_horizon > self.horizon:
        #         prior_absolute_actions = prior_absolute_actions[:, :self.horizon, :]
            
        #     # 4. 【关键步骤】将生成的绝对动作序列进行归一化
        #     # 我们必须使用主模型(DP)的normalizer来归一化这个绝对动作序列
        #     prior_nactions_abs = self.normalizer['action'].normalize(prior_absolute_actions)

        #     # # 4. 添加噪声并构造初始轨迹
        #     # noise = torch.randn_like(prior_nactions) * self.prior_noise_std
        #     # initial_trajectory = torch.randn(...) # 创建完整随机轨迹
        #     # initial_trajectory[..., :Da] = prior_nactions + noise

        #     # 5. 添加噪声，构造初始轨迹
        #     noise = torch.randn_like(prior_nactions_abs) * self.prior_noise_std
        #     initial_trajectory = torch.randn(size=(B, self.horizon, self.model.in_channels), device=device, dtype=dtype)
        #     initial_trajectory[..., :Da] = prior_nactions_abs + noise

         # ==================== 统一先验处理逻辑 (Universal Prior Logic) ====================
        if self.prior_policy is not None:
            # --- A. 观测步数适配 (Observation Step Adapter) ---
            # 许多先验模型(如LSTM-GMM)只看最近的一帧 (T=1)，而 DP 看 T=2
            if hasattr(self, 'prior_n_obs_steps') and self.prior_n_obs_steps < self.n_obs_steps:
                # 切片取最后 N 步
                # 假设 nobs 形状是 [B, T, ...]
                steps = self.prior_n_obs_steps
                nobs_prior = {k: v[:, -steps:] for k, v in nobs.items()}
            else:
                nobs_prior = nobs

            # --- B. 模型推理 (Inference) ---
            with torch.no_grad():
                prior_result = self.prior_policy.predict_action(nobs_prior)
            
            # 获取动作输出，统一处理为 [B, H_prior, Da]
            # 注意：我们假设 prior_raw_actions 是【物理空间数值】(非归一化)
            # 如果你的先验模型输出是归一化的，请在此处先调用先验模型的 unnormalize
            prior_raw_actions = prior_result['action'] 

            # --- C. 坐标系转换 (Relative to Absolute Conversion) ---
            # 这是一个自动判断逻辑，基于配置标志
            is_relative = getattr(self, 'prior_is_relative', True) # 默认为 True，比较安全
            
            if is_relative:
                # 必须依赖 robot_state 来获取当前绝对位置
                if 'robot_state' not in obs_dict:
                    raise RuntimeError("Prior implies relative actions, but `robot_state` is missing in obs_dict.")
                
                # 获取当前时刻末端执行器的绝对位置 [B, Da]
                # 假设 robot_state 的前 Da 维对应动作维度
                current_ee_pos = obs_dict['robot_state'][:, -1, :Da]
                
                # 计算累积位移 (CumSum)
                cumsum_deltas = torch.cumsum(prior_raw_actions, dim=1)
                
                # 广播相加：当前位置 + 累积位移 = 未来绝对轨迹
                prior_actions_abs = current_ee_pos.unsqueeze(1) + cumsum_deltas
            else:
                # 如果本来就是绝对坐标 (比如在 image_abs 上训练的 IBC)
                prior_actions_abs = prior_raw_actions

            # --- D. Horizon 适配 (Padding/Truncating) ---
            # 此时 prior_actions_abs 是物理绝对坐标，形状 [B, H_prior, Da]
            prior_horizon = prior_actions_abs.shape[1]
            target_horizon = self.horizon

            if prior_horizon != target_horizon:
                if prior_horizon < target_horizon:
                    # 【填充逻辑】: 重复最后一个动作 (Repeat Last Action)
                    # 这是一个物理上最安全的假设
                    padding_len = target_horizon - prior_horizon
                    last_action = prior_actions_abs[:, -1:, :]
                    padding = last_action.expand(-1, padding_len, -1)
                    prior_actions_aligned = torch.cat([prior_actions_abs, padding], dim=1)
                else:
                    # 【截断逻辑】
                    prior_actions_aligned = prior_actions_abs[:, :target_horizon, :]
            else:
                prior_actions_aligned = prior_actions_abs

            # --- E. 归一化与注入噪声 (Normalize & Inject) ---
            # 现在我们将物理空间的绝对轨迹，映射回 Diffusion Policy 的归一化空间
            prior_nactions = self.normalizer['action'].normalize(prior_actions_aligned)

            # 生成噪声
            noise = torch.randn_like(prior_nactions) * self.prior_noise_std
            
            # 构造初始轨迹
            # 形状: [B, Horizon, D_action + D_obs_feature] (取决于具体的U-Net实现)
            # 这里我们只填充动作部分
            initial_trajectory = torch.randn(
                size=(B, self.horizon, self.model.in_channels), 
                device=device, 
                dtype=dtype
            )
            initial_trajectory[..., :Da] = prior_nactions + noise
        # ==================== 逻辑结束 ====================

        # run sampling
        nsample = self.conditional_sample(
            cond_data, 
            cond_mask,
            local_cond=local_cond,
            global_cond=global_cond,
            # =========== 新增参数传递 ===========
            initial_trajectory=initial_trajectory,
            # ====================================
            **self.kwargs)
        
        # unnormalize prediction
        naction_pred = nsample[...,:Da]
        action_pred = self.normalizer['action'].unnormalize(naction_pred)

        # get action
        start = To - 1
        end = start + self.n_action_steps
        action = action_pred[:,start:end]
        
        result = {
            'action': action,
            'action_pred': action_pred
        }
        return result

    # ========= training  ============
    def set_normalizer(self, normalizer: LinearNormalizer):
        self.normalizer.load_state_dict(normalizer.state_dict())

    def compute_loss(self, batch):
        # normalize input
        assert 'valid_mask' not in batch
        nobs = self.normalizer.normalize(batch['obs'])
        nactions = self.normalizer['action'].normalize(batch['action'])
        batch_size = nactions.shape[0]
        horizon = nactions.shape[1]

        # handle different ways of passing observation
        local_cond = None
        global_cond = None
        trajectory = nactions
        cond_data = trajectory
        if self.obs_as_global_cond:
            # reshape B, T, ... to B*T
            this_nobs = dict_apply(nobs, 
                lambda x: x[:,:self.n_obs_steps,...].reshape(-1,*x.shape[2:]))
            nobs_features = self.obs_encoder(this_nobs)
            # reshape back to B, Do
            global_cond = nobs_features.reshape(batch_size, -1)
        else:
            # reshape B, T, ... to B*T
            this_nobs = dict_apply(nobs, lambda x: x.reshape(-1, *x.shape[2:]))
            nobs_features = self.obs_encoder(this_nobs)
            # reshape back to B, T, Do
            nobs_features = nobs_features.reshape(batch_size, horizon, -1)
            cond_data = torch.cat([nactions, nobs_features], dim=-1)
            trajectory = cond_data.detach()

        # generate impainting mask
        condition_mask = self.mask_generator(trajectory.shape)

        # Sample noise that we'll add to the images
        noise = torch.randn(trajectory.shape, device=trajectory.device)
        bsz = trajectory.shape[0]
        # Sample a random timestep for each image
        timesteps = torch.randint(
            0, self.noise_scheduler.config.num_train_timesteps, 
            (bsz,), device=trajectory.device
        ).long()
        # Add noise to the clean images according to the noise magnitude at each timestep
        # (this is the forward diffusion process)
        noisy_trajectory = self.noise_scheduler.add_noise(
            trajectory, noise, timesteps)
        
        # compute loss mask
        loss_mask = ~condition_mask

        # apply conditioning
        noisy_trajectory[condition_mask] = cond_data[condition_mask]
        
        # Predict the noise residual
        pred = self.model(noisy_trajectory, timesteps, 
            local_cond=local_cond, global_cond=global_cond)

        pred_type = self.noise_scheduler.config.prediction_type 
        if pred_type == 'epsilon':
            target = noise
        elif pred_type == 'sample':
            target = trajectory
        else:
            raise ValueError(f"Unsupported prediction type {pred_type}")

        loss = F.mse_loss(pred, target, reduction='none')
        loss = loss * loss_mask.type(loss.dtype)
        loss = reduce(loss, 'b ... -> b (...)', 'mean')
        diffusion_loss = loss.mean()
        
        # =========== 新增的 Mutual Information Loss 计算 ===========
        # 1. 准备状态和动作表征
        # global_cond 就是我们需要的拼接后的观测特征 (B, n_obs_steps * obs_feature_dim)
        # 如果不是 obs_as_global_cond, 需要手动拼接
        if not self.obs_as_global_cond:
            # nobs_features 形状是 (B, n_obs_steps, obs_feature_dim)
            obs_rep_for_mi = nobs_features.reshape(batch_size, -1)
        else:
            obs_rep_for_mi = global_cond

        # 扁平化动作轨迹
        # nactions 形状是 (B, horizon, action_dim)
        act_rep_for_mi = nactions.reshape(batch_size, -1)

        # 2. 计算批内所有状态-动作对的分数
        # 高效的 InfoNCE 计算方法
        # 计算 (z_i, a_j) for all i, j in batch
        # obs_rep_for_mi 的形状是 (B, D_obs)
        # act_rep_for_mi 的形状是 (B, D_act)
        # 我们需要计算一个 (B, B) 的分数矩阵
        obs_rep_expanded = obs_rep_for_mi.unsqueeze(1).expand(-1, batch_size, -1) # (B, B, D_obs)
        act_rep_expanded = act_rep_for_mi.unsqueeze(0).expand(batch_size, -1, -1) # (B, B, D_act)
        
        # 将形状变为 (B*B, D) 以便送入评分网络
        all_scores = self.mi_estimator(
            obs_rep_expanded.reshape(batch_size * batch_size, -1),
            act_rep_expanded.reshape(batch_size * batch_size, -1)
        ).reshape(batch_size, batch_size) # (B, B)

        # all_scores[i, j] 对应 score(z_i, a_j)
        # 正样本在对角线上

        # 3. 计算 InfoNCE Loss
        # 创建标签，对于第i个样本，其正样本在第i个位置
        labels = torch.arange(batch_size, device=trajectory.device)
        mi_loss = self.info_nce_loss(all_scores / self.mi_temperature, labels)
        # ========================================================

        # =========== 最终的总损失 ===========
        total_loss = diffusion_loss + self.mi_loss_weight * mi_loss
        
        # 返回总损失，而不是原来的loss
        return total_loss, diffusion_loss, mi_loss