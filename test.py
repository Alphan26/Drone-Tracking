import json

# İncelemek istediğin JSON dosyasının adını buraya yaz
dosya_yolu = "visible.json" 

with open(dosya_yolu, 'r') as f:
    veri = json.load(f)

toplam_kare = len(veri["exist"])
görünür_drone = sum(veri["exist"])

print(f"Bu dosyadaki toplam kare sayısı: {toplam_kare}")
print(f"Drone'un göründüğü kare sayısı: {görünür_drone}")