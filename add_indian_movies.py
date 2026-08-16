import os
import random
import time

item_path = r"d:\Desktop\GENZ MOVIE\movie-recommender\data\ml-100k\ml-100k\u.item"
data_path = r"d:\Desktop\GENZ MOVIE\movie-recommender\data\ml-100k\ml-100k\u.data"

# Format: movie_id|title|release_date|video_date|url|unknown|Action|Adventure|Animation|Childrens|Comedy|Crime|Documentary|Drama|Fantasy|FilmNoir|Horror|Musical|Mystery|Romance|SciFi|Thriller|War|Western
movies_to_add = [
    # Hindi (1688-1690)
    "1688|3 Idiots (2009)|25-Dec-2009|||0|0|0|0|0|1|0|0|1|0|0|0|0|0|0|0|0|0|0\n",
    "1689|Dangal (2016)|23-Dec-2016|||0|1|0|0|0|0|0|0|1|0|0|0|0|0|0|0|0|0|0\n",
    "1690|Sholay (1975)|15-Aug-1975|||0|1|1|0|0|0|0|0|0|0|0|0|0|0|0|0|0|0|0\n",
    # Telugu (1691-1693)
    "1691|Baahubali: The Beginning (2015)|10-Jul-2015|||0|1|1|0|0|0|0|0|0|1|0|0|0|0|0|0|0|0|0\n",
    "1692|RRR (2022)|25-Mar-2022|||0|1|0|0|0|0|0|0|1|0|0|0|0|0|0|0|0|1|0\n",
    "1693|Pushpa: The Rise (2021)|17-Dec-2021|||0|1|0|0|0|0|0|0|0|0|0|0|0|0|0|0|1|0|0\n",
    # Tamil (1694-1696)
    "1694|Vikram (2022)|03-Jun-2022|||0|1|0|0|0|0|0|0|0|0|0|0|0|0|0|0|1|0|0\n",
    "1695|Enthiran (2010)|01-Oct-2010|||0|1|0|0|0|0|0|0|0|0|0|0|0|0|0|1|0|0|0\n",
    "1696|Kaithi (2019)|25-Oct-2019|||0|1|0|0|0|0|0|0|0|0|0|0|0|0|0|0|1|0|0\n"
]

with open(item_path, 'r', encoding='latin-1') as f:
    if "1688|" in f.read():
        print("Movies already added.")
        exit(0)

with open(item_path, 'a', encoding='latin-1') as f:
    for m in movies_to_add:
        f.write(m)

ratings_to_add = []
current_time = int(time.time())

random.seed(42)
for movie_id in range(1688, 1697):
    for _ in range(4):
        user_id = random.randint(1, 943)
        rating = random.randint(3, 5)
        ratings_to_add.append(f"{user_id}\t{movie_id}\t{rating}\t{current_time}\n")

with open(data_path, 'a', encoding='utf-8') as f:
    for r in ratings_to_add:
        f.write(r)

print("Added Indian movies successfully.")
