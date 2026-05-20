from PIL import Image

if __name__ == '__main__':
    img = Image.open('test_photo.jpg')
    img = img.rotate(-90, expand=True)
    img.save('test_photo_fixed.jpg')
    print("Image rotated and saved as test_photo_fixed.jpg")
