import os
import hydra
import numpy as np
import random

from cliport import tasks
from cliport.dataset import RavensDataset
from cliport.environments.environment import Environment
from cliport.utils import utils

import pybullet

OBJECT_LIST = {
            'google': [
                'alarm clock',
                'android toy',
                'ball puzzle',
                'black and blue sneakers',
                'black boot with leopard print',
                'black fedora',
                'black razer mouse',
                'black sandal',
                'black shoe with green stripes',
                'black shoe with orange stripes',
                'brown fedora',
                'bull figure',
                'butterfinger chocolate',
                'c clamp',
                'can opener',
                'crayon box',
                'dinosaur figure',
                'dog statue',
                'frypan',
                'green and white striped towel',
                'grey soccer shoe with cleats',
                'hammer',
                'hard drive',
                'honey dipper',
                'light brown boot with golden laces',
                'lion figure',
                'magnifying glass',
                'mario figure',
                'nintendo 3ds',
                'nintendo cartridge',
                'office depot box',
                'orca plush toy',
                'pepsi gold caffeine free box',
                'pepsi max box',
                'pepsi next box',
                'pepsi wild cherry box',
                'porcelain cup',
                'porcelain salad plate',
                'porcelain spoon',
                'purple tape',
                'red and white flashlight',
                'red and white striped towel',
                'red cup',
                'rhino figure',
                'rocket racoon figure',
                'scissors',
                'screwdriver',
                'silver tape',
                'spatula with purple head',
                'spiderman figure',
                'tablet',
                'toy school bus',
                'toy train',
                'unicorn toy',
                'white razer mouse',
                'yoshi figure',
            ],
            'stacking': ['block'],
            'bowl': ['bowl'],
            'container': ['brown box'],
            'zone': ['zone'],
            'kitting': {
                    "letter R shape": 0,
                    "letter A shape": 1,
                    "triangle": 2,
                    "square": 3,
                    "plus": 4,
                    "letter T shape": 5,
                    "diamond": 6,
                    "pentagon": 7,
                    "rectangle": 8,
                    "flower": 9,
                    "star": 10,
                    "circle": 11,
                    "letter G shape": 12,
                    "letter V shape": 13,
                    "letter E shape": 14,
                    "letter L shape": 15,
                    "ring": 16,
                    "hexagon": 17,
                    "heart": 18,
                    "letter M shape": 19,
                    }
                    }

@hydra.main(config_path='./cfg', config_name='data')
def main(cfg):
    env = Environment(
        cfg['assets_root'],
        disp=cfg['disp'],
        shared_memory=cfg['shared_memory'],
        hz=480,
        record_cfg=cfg['record']
    )

    POS = [0.5, 0., 0.]
    ROT = utils.eulerXYZ_to_quatXYZW((0, 0, np.pi / 2))
    assets_root = cfg['assets_root']

    urdf_paths = None

    all_object_images = {}
    for folders in OBJECT_LIST.keys():
        obj_list = OBJECT_LIST[folders]
        if folders == 'google':
            task = tasks.names['packing-seen-google-objects-seq']()
            task.mode = cfg['mode']
            object_template = 'google/object-template.urdf'
            for obj_name in obj_list:
                env.set_task(task)
                env.reset_obj_vima()
                

                object_name_with_underscore = obj_name.replace(" ", "_")
                mesh_file = os.path.join(assets_root,
                                         'google',
                                         'meshes_fixed',
                                         f'{object_name_with_underscore}.obj')
                texture_file = os.path.join(assets_root,
                                            'google',
                                            'textures',
                                            f'{object_name_with_underscore}.png')

                shape_size=0.63
                replace = {'FNAME': (mesh_file,),
                            'SCALE': [shape_size, shape_size, shape_size],
                            'COLOR': (0.2, 0.2, 0.2)}
                urdf = task.fill_template(os.path.join(assets_root, object_template), replace)

                slight_tilt = utils.q_mult(ROT, (-0.1736482, 0, 0, 0.9848078))
                ps = ((POS[0], POS[1], POS[2]+0.05), slight_tilt)
                box_id = env.add_object(urdf, ps)
                if os.path.exists(urdf):
                    os.remove(urdf)

                texture_id = pybullet.loadTexture(texture_file)
                pybullet.changeVisualShape(box_id, -1, textureUniqueId=texture_id)
                pybullet.changeVisualShape(box_id, -1, rgbaColor=[1, 1, 1, 1])

                
                pybullet.configureDebugVisualizer(pybullet.COV_ENABLE_RENDERING, 1)

                for i in range(480):
                    pybullet.stepSimulation()
                obs, _, _, _ = env.step_fake()
                segm_topdown = obs['segm'][-1]
                final_segm_topdown = np.ones_like(segm_topdown)*255
                final_segm_topdown[segm_topdown==box_id] = 0.
                segm_side = obs['segm'][0]
                final_segm_side = np.ones_like(segm_side)*255
                final_segm_side[segm_side==box_id] = 0.
                assets = {'color': {'front': obs['color'][0], 'top': obs['color'][-1]}, 
                           'segm': {'front': final_segm_side, 'top': final_segm_topdown, 'obj_info':{'obj_id': 0, 'obj_name': obj_name, 'obj_color': 'normal'}}}
                
                assert assets['color']['front'].shape == (480,640,3)
                all_object_images[obj_name] = assets
        elif folders == 'kitting':
            task = tasks.names['packing-shapes']()
            task.mode = cfg['mode']
            template = 'kitting/object-template.urdf'
            
            all_color_names = utils.TRAIN_COLORS+utils.EVAL_COLORS
            color_dict = {cn: utils.COLORS[cn] for cn in all_color_names}

            for obj_name in obj_list:
                for color_name in color_dict.keys():
                    colors = color_dict[color_name]
                    env.set_task(task)
                    env.reset_obj_vima()
                    
                    shape = obj_list[obj_name]
                    fname = os.path.join(assets_root, folders, f'{shape:02d}.obj')

                    scale = [0.003, 0.003, 0.001]
                    replace = {'FNAME': (fname,),
                                'SCALE': scale,
                                'COLOR': (0.2, 0.6, 0.2)}
                    urdf = task.fill_template(os.path.join(assets_root, template), replace)

                    # slight_tilt = utils.q_mult(ROT, (-0.1736482, 0, 0, 0.9848078))
                    ps = ((POS[0], POS[1], POS[2]+0.05), ROT)
                    box_id = env.add_object(urdf, ps)
                    pybullet.changeVisualShape(box_id, -1, rgbaColor=colors + [1])
                    if os.path.exists(urdf):
                        os.remove(urdf)

                    
                    pybullet.configureDebugVisualizer(pybullet.COV_ENABLE_RENDERING, 1)

                    for i in range(480):
                        pybullet.stepSimulation()
                    obs, _, _, _ = env.step_fake()
                    segm_topdown = obs['segm'][-1]
                    final_segm_topdown = np.ones_like(segm_topdown)*255
                    final_segm_topdown[segm_topdown==box_id] = 0.
                    segm_side = obs['segm'][0]
                    final_segm_side = np.ones_like(segm_side)*255
                    final_segm_side[segm_side==box_id] = 0.
                    assets = {'color': {'front': obs['color'][0], 'top': obs['color'][-1]}, 
                            'segm': {'front': final_segm_side, 'top': final_segm_topdown, 'obj_info':{'obj_id': 0, 'obj_name': obj_name, 'obj_color': color_name}}}
                    
                    assert assets['color']['front'].shape == (480,640,3)
                    all_object_images[" ".join([color_name, obj_name])] = assets
        elif folders == 'container':
            task = tasks.names['packing-seen-google-objects-seq']()
            task.mode = cfg['mode']
            for obj_name in obj_list:
                env.set_task(task)
                env.reset_obj_vima()
                # Add container box.
                zone_size = (0.25, 0.25, 0.05)
                half = np.float32(zone_size) / 2
                replace = {'DIM': zone_size, 'HALF': half}
                container_template = 'container/container-template.urdf'
                container_urdf = task.fill_template(os.path.join(assets_root, container_template), replace)
                ps = ((POS[0], POS[1], POS[2]+0.05), ROT)
                box_id = env.add_object(container_urdf, ps)

                pybullet.configureDebugVisualizer(pybullet.COV_ENABLE_RENDERING, 1)

                for i in range(480):
                    pybullet.stepSimulation()
                obs, _, _, _ = env.step_fake()
                segm_topdown = obs['segm'][-1]
                final_segm_topdown = np.ones_like(segm_topdown)*255
                final_segm_topdown[segm_topdown==box_id] = 0.
                segm_side = obs['segm'][0]
                final_segm_side = np.ones_like(segm_side)*255
                final_segm_side[segm_side==box_id] = 0.
                assets = {'color': {'front': obs['color'][0], 'top': obs['color'][-1]}, 
                           'segm': {'front': final_segm_side, 'top': final_segm_topdown, 'obj_info':{'obj_id': 0, 'obj_name': obj_name, 'obj_color': 'normal'}}}
                
                assert assets['color']['front'].shape == (480,640,3)
                all_object_images[obj_name] = assets
        elif folders == 'zone':
            task = tasks.names['separating-piles-seen-colors']()
            task.mode = cfg['mode']
            all_color_names = utils.TRAIN_COLORS+utils.EVAL_COLORS
            color_dict = {cn: utils.COLORS[cn] for cn in all_color_names}
            for obj_name in obj_list:
                for color_name in color_dict.keys():
                    colors = color_dict[color_name]

                    env.set_task(task)
                    env.reset_obj_vima()
                    # Add container box.
                    zone_size = (0.15, 0.15, 0)
                    ps = ((POS[0], POS[1], POS[2]+0.05), ROT)
                    box_id = env.add_object('zone/zone.urdf', ps, 'fixed')
                    pybullet.changeVisualShape(box_id, -1, rgbaColor=colors + [1])

                    pybullet.configureDebugVisualizer(pybullet.COV_ENABLE_RENDERING, 1)

                    for i in range(480):
                        pybullet.stepSimulation()
                    obs, _, _, _ = env.step_fake()
                    segm_topdown = obs['segm'][-1]
                    final_segm_topdown = np.ones_like(segm_topdown)*255
                    final_segm_topdown[segm_topdown==box_id] = 0.
                    segm_side = obs['segm'][0]
                    final_segm_side = np.ones_like(segm_side)*255
                    final_segm_side[segm_side==box_id] = 0.
                    assets = {'color': {'front': obs['color'][0], 'top': obs['color'][-1]}, 
                            'segm': {'front': final_segm_side, 'top': final_segm_topdown, 'obj_info':{'obj_id': 0, 'obj_name': obj_name, 'obj_color': 'normal'}}}
                    
                    assert assets['color']['front'].shape == (480,640,3)
                    all_object_images[" ".join([color_name, obj_name])] = assets
        else:
            task = tasks.names['put-block-in-bowl-seen-colors']()
            task.mode = cfg['mode']

            all_color_names = task.get_colors()
            all_color_names = utils.TRAIN_COLORS+utils.EVAL_COLORS
            color_dict = {cn: utils.COLORS[cn] for cn in all_color_names}

            for obj_name in obj_list:
                for color_name in color_dict.keys():
                    colors = color_dict[color_name]
                    env.set_task(task)
                    env.reset_obj_vima()

                    urdf = os.path.join(assets_root, folders, obj_name+'.urdf')
                    
                    ps = ((POS[0], POS[1], POS[2]+0.05), ROT)
                    box_id = env.add_object(urdf, ps)
                    pybullet.changeVisualShape(box_id, -1, rgbaColor=colors + [1])

                    pybullet.configureDebugVisualizer(pybullet.COV_ENABLE_RENDERING, 1)

                    for i in range(480):
                        pybullet.stepSimulation()
                    obs, _, _, _ = env.step_fake()
                    segm_topdown = obs['segm'][-1]
                    final_segm_topdown = np.ones_like(segm_topdown)*255
                    final_segm_topdown[segm_topdown==box_id] = 0.
                    segm_side = obs['segm'][0]
                    final_segm_side = np.ones_like(segm_side)*255
                    final_segm_side[segm_side==box_id] = 0.
                    assets = {'color': {'front': obs['color'][0], 'top': obs['color'][-1]}, 
                            'segm': {'front': final_segm_side, 'top': final_segm_topdown, 'obj_info':{'obj_id': 0, 'obj_name': obj_name, 'obj_color': color_name}}}
                    
                    assert assets['color']['front'].shape == (480,640,3)
                    all_object_images[" ".join([color_name, obj_name])] = assets


    np.save('object_images.npy', all_object_images)



if __name__ == "__main__":
    main()