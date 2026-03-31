from gem.clip_preprocess import CLIP_processor
from sklearn.metrics.pairwise import cosine_similarity

processor = CLIP_processor()

a=processor.get_clip_text_feature('green block')
b=processor.get_clip_text_feature('yellow block')
score = cosine_similarity(a,b)
print(1)