from PIL import Image
im = Image.open("assets/photo.jpg").convert("RGBA")
im.save("assets/icon.ico", sizes=[(16,16),(32,32),(48,48),(64,64),(128,128),(256,256)])
