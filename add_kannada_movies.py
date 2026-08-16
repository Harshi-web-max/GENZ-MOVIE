import os
import random
import time

item_path = r"data\ml-100k\ml-100k\u.item"
data_path = r"data\ml-100k\ml-100k\u.data"

# Check if 1683 is already in the file to prevent double-adding
with open(item_path, 'r', encoding='latin-1') as f:
    lines = f.readlines()
    if any(line.startswith("1683|") for line in lines):
        print("Movies already added.")
        exit()

# Format: movie_id|title|release_date|video_date|url|unknown|Action|Adventure|Animation|Childrens|Comedy|Crime|Documentary|Drama|Fantasy|FilmNoir|Horror|Musical|Mystery|Romance|SciFi|Thriller|War|Western
movies_to_add = [
    "1683|KGF: Chapter 1 (2018)|21-Dec-2018|||0|1|0|0|0|0|0|0|1|0|0|0|0|0|0|0|0|0|0\n",
    "1684|Kantara (2022)|30-Sep-2022|||0|1|0|0|0|0|0|0|1|0|0|0|0|0|0|0|1|0|0\n",
    "1685|Mungaru Male (2006)|29-Dec-2006|||0|0|0|0|0|0|0|0|0|0|0|0|1|0|1|0|0|0|0\n",
    "1686|Lucia (2013)|06-Sep-2013|||0|0|0|0|0|0|0|0|0|0|0|0|0|0|1|1|1|0|0\n",
    "1687|Ulidavaru Kandanthe (2014)|28-Mar-2014|||0|0|0|0|0|0|1|0|1|0|0|0|0|1|0|0|0|0|0\n"
]

with open(item_path, 'a', encoding='latin-1') as f:
    for m in movies_to_add:
        f.write(m)

ratings_to_add = []
current_time = int(time.time())

random.seed(42)
for movie_id in range(1683, 1688):
    for _ in range(4):
        user_id = random.randint(1, 943)
        rating = random.randint(3, 5)
        ratings_to_add.append(f"{user_id}\t{movie_id}\t{rating}\t{current_time}\n")

with open(data_path, 'a', encoding='utf-8') as f:
    for r in ratings_to_add:
        f.write(r)

print("Added movies and ratings successfully.")
