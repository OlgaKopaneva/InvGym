from gymnasium.envs.registration import register

register(
    id="rl_for_im/InventoryManagement",
    entry_point="rl_for_im.envs.im:InventoryManagement",
)
