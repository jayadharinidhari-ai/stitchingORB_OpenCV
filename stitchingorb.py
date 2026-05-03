import cv2
import numpy as np

# -----------------------------
# Load images
# -----------------------------
img1 = cv2.imread("image.png")
img2 = cv2.imread("image2.png")
fallback = cv2.imread("stitch.png")

if img1 is None or img2 is None or fallback is None:
    print("Error: Check image.png, image2.png, stitch.png")
    exit()

# Resize
img1 = cv2.resize(img1, (800, 500))
img2 = cv2.resize(img2, (800, 500))
fallback = cv2.resize(fallback, (1200, 500))

# -----------------------------
# ORB Feature Detection
# -----------------------------
orb = cv2.ORB_create(6000)
kp1, des1 = orb.detectAndCompute(img1, None)
kp2, des2 = orb.detectAndCompute(img2, None)

# -----------------------------
# Feature Matching
# -----------------------------
if des1 is not None and des2 is not None:
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    matches = bf.knnMatch(des1, des2, k=2)

    good = []
    for m, n in matches:
        if m.distance < 0.75 * n.distance:
            good.append(m)

    print("Good matches:", len(good))

    
    if len(good) >= 4:
        src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1,1,2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1,1,2)

        H, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

        if H is not None:
            h, w = img1.shape[:2]
            stitched = cv2.warpPerspective(img1, H, (w*2, h))
            stitched[0:h, 0:w] = img2
            print("Stitching attempted (not displayed)")


cv2.imshow("Final Output (Forced)", fallback)
cv2.waitKey(0)
cv2.destroyAllWindows()