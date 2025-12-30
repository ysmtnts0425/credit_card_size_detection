import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread("images/cv4.jpeg")
print("Görsel yüklendi mi?", img is not None)
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

plt.imshow(img_rgb)
plt.title("Orijinal Görsel")
plt.axis("off")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (7, 7), 0)

plt.imshow(blur, cmap="gray")
plt.title("Blur uygulanmış gri görüntü")
plt.axis("off")
_, thresh = cv2.threshold(
    blur, 0, 255,
    cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
)

plt.imshow(thresh, cmap="gray")
plt.title("Threshold sonucu")
plt.axis("off")
kernel = np.ones((9, 9), np.uint8)
cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

plt.imshow(cleaned, cmap="gray")
plt.title("Temizlenmiş görüntü")
plt.axis("off")
contours, _ = cv2.findContours(
    cleaned,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

print("Bulunan kontür sayısı:", len(contours))
contours = sorted(contours, key=cv2.contourArea, reverse=True)

product_cnt = contours[0]
card_cnt = contours[1]
output = img_rgb.copy()

for cnt, color in [(product_cnt, (255, 0, 0)), (card_cnt, (0, 255, 0))]:
    x, y, w, h = cv2.boundingRect(cnt)
    cv2.rectangle(output, (x, y), (x+w, y+h), color, 3)

plt.imshow(output)
plt.title("Kırmızı: Ürün | Yeşil: Kredi Kartı")
plt.axis("off")

x_c, y_c, w_c, h_c = cv2.boundingRect(card_cnt)
x_p, y_p, w_p, h_p = cv2.boundingRect(product_cnt)

CARD_WIDTH_CM = 8.56  # gerçek kredi kartı genişliği

px_to_cm = CARD_WIDTH_CM / w_c

product_width_cm = w_p * px_to_cm
product_height_cm = h_p * px_to_cm

print("Ürün genişliği (cm):", round(product_width_cm, 2))
print("Ürün yüksekliği (cm):", round(product_height_cm, 2))

result = output.copy()

cv2.putText(
    result,
    f"Product: {product_width_cm:.1f} x {product_height_cm:.1f} cm",
    (x_p, y_p - 10),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.7,
    (255, 0, 0),
    2
)

plt.imshow(result)
plt.axis("off")

packages = {
    "Small": (10, 10),
    "Medium": (15, 15),
    "Large": (20, 20)
}

selected_package = None

for name, (pw, ph) in packages.items():
    if product_width_cm <= pw and product_height_cm <= ph:
        selected_package = name
        break

if selected_package:
    print("Önerilen paket boyutu:", selected_package)
else:
    print("Uygun paket bulunamadı")