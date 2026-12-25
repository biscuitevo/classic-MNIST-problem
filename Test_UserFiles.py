def ConvertImage(s):
    from PIL import Image

    img = Image.open(fr"user_files\{s}")
    img = img.convert("L")
    img = img.resize((28, 28))

    px = list(img.getdata())

    for y in range(len(px)):
        px[y] /= 255.0

    pixels = []
    for y in range(28):
        row = px[y * 28 : (y + 1) * 28]
        pixels.append(row)

    return pixels
