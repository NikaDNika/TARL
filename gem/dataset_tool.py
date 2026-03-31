import numpy as np
import os
from sklearn.metrics.pairwise import cosine_similarity
import torch
from typing import Any, Dict, List, Optional, Union

class dataTool():
    def __init__(self, dataset, task_name, mode, MULTI_TASKS_list=None):
        self.text_emb = []
        self.crops = []
        self.obj_names = []
        dataset_list = self._load_dataset_list(dataset, task_name, mode, MULTI_TASKS_list)
        
        for ds in dataset_list:
            for episode in ds:
                for step in episode:
                    # Convert pick and place text embeddings if they are torch tensors on CUDA.
                    pick_text = step['pick_text_emb']
                    if isinstance(pick_text, torch.Tensor):
                        pick_text = pick_text.cpu().numpy()
                    place_text = step['place_text_emb']
                    if isinstance(place_text, torch.Tensor):
                        place_text = place_text.cpu().numpy()
                    
                    # Accumulate both pick and place embeddings and crops.
                    self.text_emb.append(pick_text)
                    self.crops.append(step['pick_crop'])
                    self.text_emb.append(place_text)
                    self.crops.append(step['place_crop'])

        self.text_embs = np.stack(self.text_emb).squeeze()
        self.crops = np.stack(self.crops)

    def _load_dataset_list(self, dataset: Any, task_name: str, mode: str, MULTI_TASKS_list: Optional[Dict[str, Any]]) -> List[Any]:
        """
        Helper method to load a list of datasets based on task name and mode.
        
        If task_name does not include 'multi':
          - If 'processed' is in task_name, load from dataset.cache.
          - Else load the crop database from dataset._path.
        Otherwise, load each subtask defined in MULTI_TASKS_list.
        """
        if 'multi' not in task_name:
            if 'processed' in task_name:
                ds = dataset.cache
            else:
                data_path = dataset._path
                if mode == 'val':
                    data_path = data_path.replace('val', 'train')
                npy_path = os.path.join(data_path, 'crop_database', 'crop_database.npy')
                ds = np.load(npy_path, allow_pickle=True)
            return [ds]
        else:
            # For multi-task scenarios.
            if 'processed' in task_name:
                ds = dataset.cache
                return [ds]
            else:
                data_path = dataset.root_path
                task_list = MULTI_TASKS_list[task_name]['train']
                ds_list = []
                for subtask in task_list:
                    subtask_path = os.path.join(data_path, f'{subtask}-train', 'crop_database', 'crop_database.npy')
                    ds_list.append(np.load(subtask_path, allow_pickle=True))
                return ds_list

    def query_crop(self, text_emb_query):
        text_emb_query = text_emb_query.reshape(1, -1)
        scores = cosine_similarity(self.text_embs, text_emb_query)
        scores = scores[:,0]
        all_max_choices = np.argwhere(scores == np.amax(scores))
        selection = np.random.choice(all_max_choices.reshape(-1))
        # selection = np.argmax(scores)

        score = scores[selection]
        crop = self.crops[selection]
        # name = self.obj_names[selection]
        
        if score > 0.965:
            return crop, score
        else:
            return None, score

if __name__ == "__main__":
    tool = dataTool('data/pick-part-in-box-real.npy')
    text_emb_query_example = tool.text_embs[0]
    crop, score = tool.query_crop(text_emb_query_example)