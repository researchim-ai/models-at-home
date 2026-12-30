

export const initial = {
  online_env:'', online_after:30, online_horizon:16, online_group:4, online_eval:4, online_sigma:0.2, seed:42,
  offline_method:'bc', discount:.99, target_tau:.005, iql_expectile:.7, adv_temperature:1, cql_alpha:1,
  freeze_vision_tower:true,policy_camera_key:'',policy_revision:'',policy_train_expert_only:true,act_pretrained_backbone:false,act_dim_model:256,act_encoder_layers:4,
  research_diagnostics:false,model_blueprint_spec:null as Record<string,unknown>|null,source_blueprint_spec:null as Record<string,unknown>|null,model_blueprint:'',vision_image_size:32,vision_patch_size:8,
  domain: 'robotics', architecture: 'native_vla', training_backend: 'transformers', action_type: 'continuous', model_path: '', dataset_path: '', val_data_path: '',
  action_dim: 7, action_horizon: 8, state_dim: 7, hidden_dim: 128, image_size: 64, vision_grid: 4, batch_size: 8,
  gradient_accumulation: 1, learning_rate: 0.0003, max_steps: 500, save_every: 100, eval_every: 20,
  mixed_precision: 'bf16', device: 'auto', tuning_method: 'full', seq_len: 2048, max_pixels: 65536,
  action_names: [] as string[], discrete_classes: [] as number[], discrete_names: [] as string[], discrete_labels: [] as string[][],
}

export const standalonePolicies: Record<string,{name:string;model:string;objective:string;note:string;paper:string}> = {
  act:{name:'ACT',model:'',objective:'L1 + CVAE KL',note:'Изображение + состояние. ACT не использует текст инструкции. Обучение с нуля или ACT checkpoint; одна камера.',paper:'https://arxiv.org/abs/2304.13705'},
  smolvla:{name:'SmolVLA',model:'lerobot/smolvla_base',objective:'Flow matching',note:'Готовая политика LeRobot: изображение + инструкция + состояние. Обучается action expert; Full здесь означает без LoRA, заморозка backbone настраивается отдельно.',paper:'https://arxiv.org/abs/2506.01844'},
  pi0:{name:'π0',model:'lerobot/pi0_base',objective:'Flow matching',note:'LeRobot/OpenPI. Требуются полные action chunks, совместимые размерности и доступ к tokenizer PaliGemma. Крупная модель.',paper:'https://arxiv.org/abs/2410.24164'},
  openvla:{name:'OpenVLA',model:'openvla/openvla-7b',objective:'Action-token cross entropy',note:'Оригинальная 7B политика: изображение + инструкция → 7D действие. Horizon=1, state_dim=0, gripper в [0,1]. Требует CUDA.',paper:'https://arxiv.org/abs/2406.09246'},
}

export const presets = {
  robotics: { action_type: 'continuous', action_dim: 7, state_dim: 7, action_horizon: 8,
    action_names: ['dx', 'dy', 'dz', 'droll', 'dpitch', 'dyaw', 'gripper'], discrete_classes: [] as number[], discrete_names: [] as string[], discrete_labels: [] as string[][] },
  simulation: { action_type: 'hybrid', action_dim: 2, state_dim: 0, action_horizon: 4,
    action_names: ['steering', 'throttle'], discrete_classes: [6], discrete_names: ['command'], discrete_labels: [['none', 'jump', 'interact', 'reload', 'menu', 'confirm']] },
  desktop: { action_type: 'hybrid', action_dim: 3, state_dim: 0, action_horizon: 4,
    action_names: ['mouse_dx', 'mouse_dy', 'scroll'], discrete_classes: [4, 16], discrete_names: ['mouse_button', 'key'], discrete_labels: [['none', 'left', 'right', 'middle'], ['none', 'up', 'down', 'left', 'right', 'enter', 'escape', 'space', 'tab', 'backspace', 'ctrl', 'shift', 'alt', 'a', 'c', 'v']] },
}
