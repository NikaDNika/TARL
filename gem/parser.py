import copy
import numpy as np
import os
import cv2

def parse_instruction(task, lang_goal, subtask=None):
    if task == 'multi-language-conditioned':
        assert (subtask is not None)
        task = copy.copy(subtask)

    if 'done' in lang_goal or 'solve' in lang_goal:
        return lang_goal, lang_goal
    else:
        if "put-block-in-bowl" in task:
            pick_goal = " ".join(lang_goal.split(' ')[2:4])
            place_goal = " ".join(lang_goal.split(' ')[6:])
        elif "stack-block-pyramid-seq" in task:
            # "put the {pick} block on {place}"
            pp_split = lang_goal.split(' on ')
            pick_goal = " ".join(pp_split[0].split(' ')[2:])
            place_goal = " ".join(pp_split[1].split(' ')[1:])
        elif "assembling-kits-seq" in task:
            # "put the {color} {obj} in the {loc}{obj} hole"
            pp_split = lang_goal.split(' in ')
            pick_goal = " ".join(pp_split[0].split(' ')[2:])
            place_goal = " ".join(pp_split[1].split(' ')[1:])
        elif "google-objects-seq" in task:
            # "pack the {obj} in the brown box"
            pp_split = lang_goal.split(' in ')
            pick_goal = " ".join(pp_split[0].split(' ')[2:])
            place_goal = " ".join(pp_split[1].split(' ')[1:])
        elif "google-objects-seq" in task:
            # "pack the {obj} in the brown box"
            pp_split = lang_goal.split(' in ')
            pick_goal = " ".join(pp_split[0].split(' ')[2:])
            place_goal = " ".join(pp_split[1].split(' ')[1:])
        elif "google-objects-group" in task:
            # "pack all the {obj} objects in the brown box"
            pp_split = lang_goal.split(' in ')
            pick_goal = " ".join(pp_split[0].split(' ')[2:-1])
            place_goal = " ".join(pp_split[1].split(' ')[1:])
        elif "packing-boxes-pairs" in task:
            # "pack all the {colors} blocks into the brown box"
            pp_split = lang_goal.split(' into ')
            pick_goal = " ".join(pp_split[0].split(' ')[2:])
            place_goal = " ".join(pp_split[1].split(' ')[1:])
        elif "separating-piles" in task:
            # "push the pile of {block_color} blocks into the {square_color} square"
            pp_split = lang_goal.split(' into ')
            pick_goal = " ".join(pp_split[0].split(' ')[4:])
            place_goal = " ".join(pp_split[1].split(' ')[1:])
        elif "towers-of-hanoi" in task:
            # "move the {obj} ring to the {loc}"
            pp_split = lang_goal.split(' to ')
            pick_goal = " ".join(pp_split[0].split(' ')[2:])
            place_goal = " ".join(pp_split[1].split(' ')[1:])
        elif "align-rope" in task:
            # "align the rope from {direction}"
            pp_split = lang_goal.split(' from ')
            pick_goal = "rope"
            place_goal = " ".join(pp_split[1].split(' '))
        elif "packing-shapes" in task:
            # "pack the {obj} in the brown box"
            pp_split = lang_goal.split(' in ')
            pick_goal = " ".join(pp_split[0].split(' ')[2:])
            place_goal = " ".join(pp_split[1].split(' ')[1:])
        elif "put-block-in-box-real" in task:
            # pick: pick {color} block and place into the brown box
            pick_goal = " ".join(lang_goal.split(' ')[1:3])
            place_goal = "brown box"
        elif "pick-part-in-box-real" in task:
            # pick: pick {color} block and place into the brown box
            pp_split = lang_goal.split(' and ')
            pick_goal = " ".join(pp_split[0].split(' ')[1:])
            place_goal = "brown box"
        elif "visual-manipulation" in task:
            # pick: pick {color} block and place into the brown box
            pp_split = lang_goal.split(' into ')
            pick_goal = " ".join(pp_split[0].split(' ')[2:])
            place_goal = " ".join(pp_split[1].split(' ')[1:])
        elif "processed" in task:
            if "pyramid" in task:
            # pick: pick {something} and place into {something}
                pick, place = lang_goal.split(' on ')
                pick_goal = " ".join(pick.split(' ')[1:-2])
                place_goal = " ".join(place.split(' ')[:])
            else:
                if lang_goal.count(' and ') == 2:
                    # temp solution for pyramid in multitask training 
                    
                    pick, place = lang_goal.split(' on ')
                    pick_goal = " ".join(pick.split(' ')[1:-2])
                    place_goal = " ".join(place.split(' ')[:])
                else:  
                    if lang_goal == 'pick navy teal block on black square':
                        lang_goal = 'pick navy teal block and place on black square'
                    pick, place = lang_goal.split(' and ')
                    pick_goal = " ".join(pick.split(' ')[1:])
                    place_goal = " ".join(place.split(' ')[2:])
        else:
            NotImplementedError
        
        return pick_goal, place_goal
    


def get_vima_prompt(task):
    if "put-block-in-bowl" in task:
        prompt = 'Put the {dragged_obj_1} into the {base_obj}.'
    elif "stack-block-pyramid-seq" in task:
        # "put the {pick} block on {place}"
        prompt = 'Put the {dragged_obj_1} on {base_obj}.'
    elif "assembling-kits-seq" in task:
        # "put the {color} {obj} in the {loc}{obj} hole"
        prompt = 'Put the {dragged_obj_1} in the {base_obj}.'
    elif "google-objects-seq" in task:
        # "pack the {obj} in the brown box"
        prompt = 'Pack the {dragged_obj_1} in the {base_obj}.'
    elif "google-objects-seq" in task:
        # "pack the {obj} in the brown box"
        prompt = 'Pack the {dragged_obj_1} in the {base_obj}.'
    elif "google-objects-group" in task:
        # "pack all the {obj} objects in the brown box"
        prompt = 'Pack all the {dragged_obj_1} in the {base_obj}.'
    elif "packing-boxes-pairs" in task:
        # "pack all the {colors} blocks into the brown box"
        prompt = 'Pack all the {dragged_obj_1} into the {base_obj}.'
    elif "separating-piles" in task:
        # "push the pile of {block_color} blocks into the {square_color} square"
        prompt = 'Pack the pile of {dragged_obj_1} into the {base_obj}.'
    elif "towers-of-hanoi" in task:
        # "move the {obj} ring to the {loc}"
        prompt = 'Move the {dragged_obj_1} to the {base_obj}.'
    elif "align-rope" in task:
        # "align the rope from {direction}"
        prompt = 'Align the rope from {base_obj}.'
    elif "packing-shapes" in task:
        # "pack the {obj} in the brown box"
        prompt = 'Pack the {dragged_obj_1} in the {base_obj}.'
    elif "put-block-in-box-real" in task:
        # pick: pick {color} block and place into the brown box
        prompt = 'Pick {dragged_obj_1} and place into the {base_obj}.'
    elif "pick-part-in-box-real" in task:
        # pick: pick {color} block and place into the brown box
        prompt = 'Pick {dragged_obj_1} and place into the {base_obj}.'
    
    else:
        NotImplementedError
        
    return prompt


def visual_prompt_lookup(object_name, visual_prompt_dict):
    if object_name.split(" ")[0] == 'the':
        object_name = " ".join(object_name.split(" ")[1:])
    if object_name in visual_prompt_dict.keys():
        rgb_prompt = visual_prompt_dict[object_name]['color']
        segm_prompt = visual_prompt_dict[object_name]['segm']
    elif " ".join(object_name.split(' ')[-4:]) in visual_prompt_dict.keys():
        object_name = " ".join(object_name.split(' ')[-4:])
        rgb_prompt = visual_prompt_dict[object_name]['color']
        segm_prompt = visual_prompt_dict[object_name]['segm']
    elif " ".join(object_name.split(' ')[-4:])[:-1] in visual_prompt_dict.keys():
        object_name = " ".join(object_name.split(' ')[-3:])[:-1]
        rgb_prompt = visual_prompt_dict[object_name]['color']
        segm_prompt = visual_prompt_dict[object_name]['segm']
    elif object_name.split(' ')[-1] in visual_prompt_dict.keys():
        object_name = object_name.split(' ')[-1]
        rgb_prompt = visual_prompt_dict[object_name]['color']
        segm_prompt = visual_prompt_dict[object_name]['segm']
    elif object_name.split(' ')[-1][:-1] in visual_prompt_dict.keys():
        object_name = object_name.split(' ')[-1][:-1]
        rgb_prompt = visual_prompt_dict[object_name]['color']
        segm_prompt = visual_prompt_dict[object_name]['segm']
    elif " ".join(['red'] + object_name.split(' ')) in visual_prompt_dict.keys():
        object_name = " ".join(['red'] + object_name.split(' '))
        rgb_prompt = visual_prompt_dict[object_name]['color']
        segm_prompt = visual_prompt_dict[object_name]['segm']

    obj_id = 0
    ys, xs = np.nonzero(segm_prompt['top'] == obj_id)
    xmin, xmax = np.min(xs), np.max(xs)
    ymin, ymax = np.min(ys), np.max(ys)
    x_center, y_center = (xmin + xmax) / 2, (ymin + ymax) / 2
    h, w = ymax - ymin, xmax - xmin
    bbox_prompt = np.array([[int(x_center), int(y_center), int(h), int(w)]])

    for view in ['front', 'top']:
        if rgb_prompt[view].shape == (480,640,3):
            rgb_prompt[view] = np.transpose(rgb_prompt[view], (2,0,1))

    return rgb_prompt, segm_prompt, bbox_prompt, obj_id

def process_vima_prompt(task, instruction, visual_prompt_dict):
    if "put-block-in-bowl" in task:
        prompt = 'Put the {dragged_obj_1} into the {base_obj}.'
        pick_obj, place_obj = parse_instruction(task, instruction)
        rgb_prompt_pick, segm_prompt_pick, _, _ = visual_prompt_lookup(pick_obj, visual_prompt_dict)
        rgb_prompt_place, segm_prompt_place, _, _ = visual_prompt_lookup(place_obj, visual_prompt_dict)
        pick_assets = {'rgb': rgb_prompt_pick,
                       'segm': segm_prompt_pick,
                       'placeholder_type': 'object'}
        place_assets = {'rgb': rgb_prompt_place,
                       'segm': segm_prompt_place,
                       'placeholder_type': 'object'}
        prompt_assets = {'dragged_obj_1':pick_assets, 'base_obj':place_assets}
    elif "stack-block-pyramid-seq" in task:
        # "put the {pick} block on {place}"
        prompt = 'Put the {dragged_obj_1} on {base_obj}.'
        place_location = instruction.split('on the ')[1]
        prompt = prompt.replace('{base_obj}', f'{place_location}')
        pick_obj, place_obj = parse_instruction(task, instruction)
        rgb_prompt_pick, segm_prompt_pick, _, _ = visual_prompt_lookup(pick_obj, visual_prompt_dict)
        pick_assets = {'rgb': rgb_prompt_pick,
                       'segm': segm_prompt_pick,
                       'placeholder_type': 'object'}
        prompt_assets = {'dragged_obj_1':pick_assets}
    elif "assembling-kits-seq" in task:
        # "put the {color} {obj} in the {loc}{obj} hole"
        prompt = 'Put the {dragged_obj_1} in the {base_obj}.'
        place_location = instruction.split('in the ')[1]
        prompt = prompt.replace('{base_obj}', f'{place_location}')
        pick_obj, place_obj = parse_instruction(task, instruction)
        rgb_prompt_pick, segm_prompt_pick, _, _ = visual_prompt_lookup(pick_obj, visual_prompt_dict)

        pick_assets = {'rgb': rgb_prompt_pick,
                       'segm': segm_prompt_pick,
                       'placeholder_type': 'object'}
        prompt_assets = {'dragged_obj_1':pick_assets}
    elif "google-objects-seq" in task:
        # "pack the {obj} in the brown box"
        prompt = 'Pack the {dragged_obj_1} in the {base_obj}.'
        pick_obj, place_obj = parse_instruction(task, instruction)
        rgb_prompt_pick, segm_prompt_pick, _, _ = visual_prompt_lookup(pick_obj, visual_prompt_dict)
        rgb_prompt_place, segm_prompt_place, _, _ = visual_prompt_lookup(place_obj, visual_prompt_dict)
        pick_assets = {'rgb': rgb_prompt_pick,
                       'segm': segm_prompt_pick,
                       'placeholder_type': 'object'}
        place_assets = {'rgb': rgb_prompt_place,
                       'segm': segm_prompt_place,
                       'placeholder_type': 'object'}
        prompt_assets = {'dragged_obj_1':pick_assets, 'base_obj':place_assets}
    elif "google-objects-group" in task:
        # "pack all the {obj} objects in the brown box"
        prompt = 'Pack all the {dragged_obj_1} in the {base_obj}.'
        pick_obj, place_obj = parse_instruction(task, instruction)
        rgb_prompt_pick, segm_prompt_pick, _, _ = visual_prompt_lookup(pick_obj, visual_prompt_dict)
        rgb_prompt_place, segm_prompt_place, _, _ = visual_prompt_lookup(place_obj, visual_prompt_dict)
        pick_assets = {'rgb': rgb_prompt_pick,
                       'segm': segm_prompt_pick,
                       'placeholder_type': 'object'}
        place_assets = {'rgb': rgb_prompt_place,
                       'segm': segm_prompt_place,
                       'placeholder_type': 'object'}
        prompt_assets = {'dragged_obj_1':pick_assets, 'base_obj':place_assets}
    elif "packing-boxes-pairs" in task:
        # "pack all the {colors} blocks into the brown box"
        
        color_desp = instruction.split(' blocks into ')[0][13:]
        if 'and' in color_desp:
            pick_color1, pick_color2 = color_desp.split(' and ')
            prompt = 'Pack all the {dragged_obj_1} and {dragged_obj_2} into the {base_obj}.'
            pick_obj1, pick_obj2 = " ".join([pick_color1, 'block']), " ".join([pick_color2, 'block'])
            place_obj = 'brown box'
            # prompt = prompt.replace('{dragged_obj_1}', pick_obj)
            rgb_prompt_pick1, segm_prompt_pick1, _, _ = visual_prompt_lookup(pick_obj1, visual_prompt_dict)
            rgb_prompt_pick2, segm_prompt_pick2, _, _ = visual_prompt_lookup(pick_obj2, visual_prompt_dict)
            rgb_prompt_place, segm_prompt_place, _, _ = visual_prompt_lookup(place_obj, visual_prompt_dict)
            pick1_assets = {'rgb': rgb_prompt_pick1,
                        'segm': segm_prompt_pick1,
                        'placeholder_type': 'object'}
            pick2_assets = {'rgb': rgb_prompt_pick2,
                        'segm': segm_prompt_pick2,
                        'placeholder_type': 'object'}
            place_assets = {'rgb': rgb_prompt_place,
                        'segm': segm_prompt_place,
                        'placeholder_type': 'object'}
            prompt_assets = {'base_obj':place_assets, 'dragged_obj_1':pick1_assets, 'dragged_obj_2':pick2_assets,}
        else:
            pick_color1 = color_desp
            prompt = 'Pack all the {dragged_obj_1} into the {base_obj}.'
            pick_obj1 = " ".join([pick_color1, 'block'])
            place_obj = 'brown box'
            # prompt = prompt.replace('{dragged_obj_1}', pick_obj)
            rgb_prompt_pick1, segm_prompt_pick1, _, _ = visual_prompt_lookup(pick_obj1, visual_prompt_dict)
            rgb_prompt_place, segm_prompt_place, _, _ = visual_prompt_lookup(place_obj, visual_prompt_dict)
            pick1_assets = {'rgb': rgb_prompt_pick1,
                        'segm': segm_prompt_pick1,
                        'placeholder_type': 'object'}
            place_assets = {'rgb': rgb_prompt_place,
                        'segm': segm_prompt_place,
                        'placeholder_type': 'object'}
            prompt_assets = {'base_obj':place_assets, 'dragged_obj_1':pick1_assets}
        
    elif "separating-piles" in task:
        # "push the pile of {block_color} blocks into the {square_color} square"
        prompt = 'Pack the pile of {dragged_obj_1} into the {base_obj}.'
        pick_obj, place_obj = parse_instruction(task, instruction)
        rgb_prompt_pick, segm_prompt_pick, _, _ = visual_prompt_lookup(pick_obj, visual_prompt_dict)
        rgb_prompt_place, segm_prompt_place, _, _ = visual_prompt_lookup(place_obj, visual_prompt_dict)
        pick_assets = {'rgb': rgb_prompt_pick,
                       'segm': segm_prompt_pick,
                       'placeholder_type': 'object'}
        place_assets = {'rgb': rgb_prompt_place,
                       'segm': segm_prompt_place,
                       'placeholder_type': 'object'}
        prompt_assets = {'dragged_obj_1':pick_assets, 'base_obj':place_assets}
    elif "towers-of-hanoi" in task:
        # "move the {obj} ring to the {loc}"
        prompt = 'Move the {dragged_obj_1} to the {base_obj}.'
        pick_obj, place_obj = parse_instruction(task, instruction)
        prompt = prompt.replace("{base_obj}",f"{place_obj}")
        rgb_prompt_pick, segm_prompt_pick, _, _  = visual_prompt_lookup(pick_obj, visual_prompt_dict)
        pick_assets = {'rgb': rgb_prompt_pick,
                       'segm': segm_prompt_pick,
                       'placeholder_type': 'object'}
        prompt_assets = {'dragged_obj_1':pick_assets,}
    elif "align-rope" in task:
        # "align the rope from {direction}"
        prompt = instruction
        prompt_assets = None
    elif "packing-shapes" in task:
        # "pack the {obj} in the brown box"
        prompt = 'Pack the {dragged_obj_1} in the {base_obj}.'
        pick_obj, place_obj = parse_instruction(task, instruction)
        rgb_prompt_pick, segm_prompt_pick, _, _ = visual_prompt_lookup(pick_obj, visual_prompt_dict)
        rgb_prompt_place, segm_prompt_place, _, _ = visual_prompt_lookup(place_obj, visual_prompt_dict)
        pick_assets = {'rgb': rgb_prompt_pick,
                       'segm': segm_prompt_pick,
                       'placeholder_type': 'object'}
        place_assets = {'rgb': rgb_prompt_place,
                       'segm': segm_prompt_place,
                       'placeholder_type': 'object'}
        prompt_assets = {'dragged_obj_1':pick_assets, 'base_obj':place_assets}
    elif "put-block-in-box-real" in task:
        # pick: pick {color} block and place into the brown box
        prompt = 'Pick {dragged_obj_1} and place into the {base_obj}.'
    elif "pick-part-in-box-real" in task:
        # pick: pick {color} block and place into the brown box
        prompt = 'Pick {dragged_obj_1} and place into the {base_obj}.'
    
    else:
        NotImplementedError
        
    return prompt, prompt_assets