import numpy as np, cv2


def occlusion_map(prob_fn, img, window=56, stride=28, sigma=8):
    """Drop in the predicted class probability when each window is replaced by a blurred copy."""
    blur = cv2.GaussianBlur(img, (0, 0), sigma)
    p0 = prob_fn(img[None])[0]
    c = int(p0.argmax())
    pos = [(y, x) for y in range(0, img.shape[0] - window + 1, stride) for x in range(0, img.shape[1] - window + 1, stride)]
    batch = []
    for y, x in pos:
        z = img.copy(); z[y:y + window, x:x + window] = blur[y:y + window, x:x + window]; batch.append(z)
    drop = p0[c] - prob_fn(np.stack(batch))[:, c]
    heat, cnt = np.zeros(img.shape[:2]), np.zeros(img.shape[:2])
    for (y, x), d in zip(pos, drop):
        heat[y:y + window, x:x + window] += d; cnt[y:y + window, x:x + window] += 1
    return c, heat / cnt
