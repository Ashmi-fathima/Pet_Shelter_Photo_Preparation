
import cv2 as cv
import numpy as np

# READING AND INSPECTING

color_img = cv.imread("cat.jpg")
gray_img = cv.cvtColor(color_img, cv.COLOR_BGR2GRAY)

print("Colour Image Shape:", color_img.shape)
print("Grayscale Image Shape:", gray_img.shape)

## Both images have the same height and width.
## The color image has 3 channels (BGR: Blue, Green, Red).
## Each pixel stores 3 color values.
## The grayscale image has only 1 value per pixel, representing brightness.

print("Colour pixel value:", color_img[100, 150])
print("Grayscale pixel value:", gray_img[100, 150])

## Color pixel value: [113 155 190]
## These values represent Blue, Green and Red (BGR).
## Grayscale pixel value: 161
## It represents the brightness of that pixel.190] & Grayscale pixel value: 161

error_img = cv.imread("cat.jpg")

## If the image is not found, cv.imread() returns None.
## We can check this using an if condition.
## If the value is None, display an error message.
## Otherwise, the image is loaded successfully.

if error_img is None:
    print("Error: Image not found or could not be loaded.")
else:
    print("Image loaded successfully.")

# GRAYSCALE AND RESIZING

resize_100 = cv.resize(color_img, (100, 100))
resize_300 = cv.resize(color_img, (300, 300))
resize_600 = cv.resize(color_img, (600, 600))

cv.imshow("100 x 100", resize_100)
cv.imshow("300 x 300", resize_300)
cv.imshow("600 x 600", resize_600)

cv.waitKey(0)
cv.destroyAllWindows()

cv.imwrite("outputs/cat_100.jpg", resize_100)
cv.imwrite("outputs/cat_300.jpg", resize_300)
cv.imwrite("outputs/cat_600.jpg", resize_600)

## 100 x 100: The image loses small details.
## 600 x 600: The image may look blurry or pixelated.
## 300 x 300: Gives a better balance between size and quality.
## I would choose 300 x 300 for the model.

resize_imperfect = cv.resize(color_img, (500, 100))
cv.imshow("Imperfect image", resize_imperfect)

cv.waitKey(0)
cv.destroyAllWindows()

cv.imwrite("outputs/dog_imperfect.jpg", resize_imperfect)

## The image looks vertically compressed.
## This happens because the original aspect ratio is not maintained.
## Image distortion can affect the model's performance.

# BLUR AND EDGES

blur_3 = cv.GaussianBlur(color_img, (3, 3), 0)
blur_9 = cv.GaussianBlur(color_img, (9, 9), 0)
blur_21 = cv.GaussianBlur(color_img, (21, 21), 0)

cv.imshow("Blur 3x3", blur_3)
cv.imshow("Blur 9x9", blur_9)
cv.imshow("Blur 21x21", blur_21)

cv.waitKey(0)
cv.destroyAllWindows()

cv.imwrite("outputs/dog_blur_3.jpg", blur_3)
cv.imwrite("outputs/dog_blur_9.jpg", blur_9)
cv.imwrite("outputs/dog_blur_21.jpg", blur_21)

## As the kernel size increases, the image becomes more blurry.
## This is because more neighbouring pixels are used for blurring.

edge_1 = cv.Canny(color_img, 50, 100)
edge_2 = cv.Canny(color_img, 100, 200)
edge_3 = cv.Canny(color_img, 200, 300)

cv.imshow("Canny 50-100", edge_1)
cv.imshow("Canny 100-200", edge_2)
cv.imshow("Canny 200-300", edge_3)

cv.waitKey(0)
cv.destroyAllWindows()

cv.imwrite("outputs/edges_50_100.jpg", edge_1)
cv.imwrite("outputs/edges_100_200.jpg", edge_2)
cv.imwrite("outputs/edges_200_300.jpg", edge_3)

## (50, 100): Detects more edges, including small details and noise.
## (100, 200): Detects fewer edges with less noise.
## (200, 300): Detects only strong edges and misses small details.
## I would choose (100, 200) because it gives a good balance between details and noise.

edges_original = cv.Canny(color_img, 100, 200)
edges_blurred = cv.Canny(blur_9, 100, 200)

cv.imshow("Edges - Original Image", edges_original)
cv.imshow("Edges - Blurred Image", edges_blurred)

cv.waitKey(0)
cv.destroyAllWindows()

cv.imwrite("outputs/edges_original.jpg", edges_original)
cv.imwrite("outputs/edges_blurred.jpg", edges_blurred)

## The original image contains more edges and small details.
## The blurred image shows mainly the important edges.
## Blurring removes small details and noise, helping Canny detect clearer edges.

# NUMPY IMAGES

black_img = np.zeros((200, 200), dtype=np.uint8)

white_img = np.ones((200, 200), dtype=np.uint8) * 255

## np.zeros() creates a completely black image.
## np.ones() * 255 creates a completely white image.
## Both images have a size of 200 x 200 pixels.

cv.imshow("Black Image", black_img)
cv.imshow("White Image", white_img)

cv.waitKey(0)
cv.destroyAllWindows()

cv.imwrite("outputs/black_image.jpg", black_img)
cv.imwrite("outputs/white_image.jpg", white_img)


diagonal_img = np.eye(200, dtype=np.uint8) * 255
diagonal_edges = cv.Canny(diagonal_img, 100, 200)

## np.eye() creates an image with a diagonal line of white pixels.
## The remaining pixels are black.
## Canny detects the edges of the diagonal line.

cv.imshow("Diagonal Image", diagonal_img)
cv.imshow("Canny Edges", diagonal_edges)

cv.waitKey(0)
cv.destroyAllWindows()

cv.imwrite("outputs/diagonal_image.jpg", diagonal_img)
cv.imwrite("outputs/diagonal_edges.jpg", diagonal_edges)

