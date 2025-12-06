from config import params
import numpy as np

def haps_position_generator(params, num_haps, area_size):
    """生成HAPS位置"""
    positions = []
    grid_size = area_size
    space_x = grid_size / 3
    space_y = grid_size / 2
    for i in range(num_haps):
        x = space_x * (i + 1)
        y = space_y 
        z = params.haps_height
        positions.append(np.array([x, y, z]))
    return positions

def user_position_generator(params, num_users, area_size):
    """生成用户位置"""
    positions = []
    grid_size = area_size
    space_x = grid_size / 4
    space_y = grid_size / 4
    for i in range((num_users+1)//2):
        x = space_x * (i + 1)
        y = space_y * 2
        z = 0
        positions.append(np.array([x, y, z]))
    for j in range((num_users-1)//2):
        x = space_x * 2
        y = space_y * (j*2 + 1)
        z = 0
        positions.append(np.array([x, y, z]))
    
    return positions

def leo_position_generator(params, num_leos, area_size):
    """生成LEO位置"""
    positions = []
    grid_size = area_size
    space_x = grid_size / 2
    space_y = grid_size / 3
    for i in range(num_leos):
        x = space_x 
        y = space_y * (i + 1)
        z = params.leo_height
        positions.append(np.array([x, y, z]))
    return positions