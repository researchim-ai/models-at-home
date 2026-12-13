"""Small, action-aligned public datasets with verified LeRobot v2.1 snapshots."""
CATALOG = [
    dict(id='pusht', name='PushT', repo_id='lerobot/pusht', revision='6e1d9c95aaf8abb19342e723935b6af7c54b5903',
         description='Толкание T-образного объекта. Компактные кадры, двумерные действия и состояния; удобный первый реальный датасет.',
         episodes=206, fps=10, camera='observation.image', resolution=[96,96], action_dim=2, state_dim=2, license='MIT', domain='2D manipulation'),
    dict(id='aloha_transfer', name='ALOHA Sim · Transfer Cube', repo_id='lerobot/aloha_sim_transfer_cube_human', revision='8f81f044cbc65d9c1efbe5a302e8f9f4c16a86ed',
         description='Передача куба двумя роботизированными руками. Визуальная динамика с 14 координатами управления и состояния.',
         episodes=50, fps=50, camera='observation.images.top', resolution=[640,480], action_dim=14, state_dim=14, license='MIT', domain='Bimanual robotics'),
    dict(id='aloha_insertion', name='ALOHA Sim · Insertion', repo_id='lerobot/aloha_sim_insertion_human', revision='a7de9cf6a59d1ad641d4c8e17e4f586abfe70580',
         description='Сборка в симуляции ALOHA. Контакты, согласованные движения рук и последовательности наблюдение → действие → наблюдение.',
         episodes=50, fps=50, camera='observation.images.top', resolution=[640,480], action_dim=14, state_dim=14, license='MIT', domain='Bimanual robotics'),
]
ENGLISH = {
    'pusht':'Push a T-shaped object. Small observations and 2D actions/state make this a practical first real dataset.',
    'aloha_transfer':'Bimanual cube transfer in simulation, with 14D actions and robot state.',
    'aloha_insertion':'Bimanual simulated assembly: contact dynamics and aligned observation/action sequences.',
}
for row in CATALOG:
    row['description_en'] = ENGLISH[row['id']]
    row.update(source=f"https://huggingface.co/datasets/{row['repo_id']}", format='LeRobot v2.1 → Studio episodes', training_supported=True)


def dataset_info(id):
    for item in CATALOG:
        if item['id'] == id:
            return item.copy()
    raise ValueError('Unknown world dataset')
