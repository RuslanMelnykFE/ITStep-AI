 # сегментація зображень
import ultralytics
import numpy as np
import cv2

# модель для сегментації
model = ultralytics.YOLO('../data/lesson_seg/brain-tumor-seg.pt')

# ========================================================================================== #
# Завдання 1
# Відкрийте зображення data/lesson_seg/tumor1.jpg
 # Проведіть сегментацію зображення використовуючи
 # модель data/lesson_seg/brain-tumor-seg.jpg
 # Визначте площу пухлини в пікселях.
 # Визначте площу в (1 піксель – 0,0025)
 # В залежності від площі присвойте пухлині певний тип
 #  <10 – small
 #  10-25 – middle
 #  >25 – large
 # Покажіть пухлину – за допомогою маски усі лишні
 # пікселі зробіть 0, а як назву зображення використайте її тип

def get_mask_bool(mask_data, img):
    mask = mask_data.cpu().numpy()
    mask = cv2.resize(
        mask,
        (img.shape[1], img.shape[0]),
        interpolation=cv2.INTER_NEAREST
    )
    mask = mask.astype(np.uint8)
    mask *= 255
    return mask.astype(bool)


def get_tumor_area(mask_bool):
    area = np.count_nonzero(mask_bool)
    sm_in_px = 0.0025
    return area * sm_in_px


def get_tumor_type(mask_bool):
    bottom = 10
    top = 25

    area = get_tumor_area(mask_bool)

    if area < bottom:
        return 'small'

    if area > top:
        return 'large'

    return 'middle'


def show_tumors(img,masks_data):
    for i, mask_data in enumerate(masks_data):
        mask_bool = get_mask_bool(mask_data, img)
        tumor_type = get_tumor_type(mask_bool)

        tumor = np.full_like(img, 0)
        tumor[mask_bool] = img[mask_bool]

        cv2.imshow(f'tumor: {tumor_type}', tumor)


def start_task():
    img = cv2.imread('../data/lesson_seg/tumor1.jpg')

    result = model.predict(
        img,
        device='mps',
    )[0]

    masks_data = result.masks.data
    show_tumors(img, masks_data)

    result_img = result.plot()

    cv2.imshow('result', result_img)
    cv2.waitKey(0)


start_task()


