import json

def load_posts(path):
    with open(path, "r", encoding="utf-8") as f:
        posts = json.load(f)
    return posts

#posts = load_posts("sample_data/posts.json")
#print(posts)