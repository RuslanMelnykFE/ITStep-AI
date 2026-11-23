 # сегментація зображень
import ultralytics
import numpy as np
import cv2

# модель для сегментації
# model = ultralytics.YOLO('yolo11s-seg.pt')
model = ultralytics.YOLO('../data/lesson_seg/crop-seg.pt')

# ========================================================================================== #
# Завдання 1
# Відкрийте зображення data/lesson_seg/crop3.jpg
# Проведіть сегментацію зображення використовуючи модель data/lesson_seg/crop-seg.jpg
# Покажіть усі маски рослин з підписами назви цієї рослини.
# Покажіть також самі рослини, для цього застосуйте
# маску, і всі зайві пікселі замініть на 255(зробити білий фон)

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

def start_task1():
    img = cv2.imread('../data/lesson_seg/crop3.jpg')

    result = model.predict(
        img,
        device='mps',
    )[0]

    masks_data = result.masks.data
    names = result.names
    cls = result.boxes.cls

    for i, mask_data in enumerate(masks_data):
        name = names[int(cls[i])]

        mask_bool = get_mask_bool(mask_data, img)

        plant = np.full_like(img, 255)
        plant[mask_bool] = img[mask_bool]
        cv2.imshow(f'plan-{i}: {name}', plant)

    result_img = result.plot()

    cv2.imshow('result', result_img)
    cv2.waitKey(0)


# start_task1()


# ========================================================================================== #
 # Завдання 2
 # Відкрийте зображення data/lesson_seg/crop3.jpg
 # Проведіть сегментацію зображення
 # Порахуйте розмір кожної рослини(площа маски)
 # Покажіть найбільшу рослину кожного виду

def start_task2():
    img = cv2.imread('../data/lesson_seg/crop3.jpg')

    result = model.predict(
        img,
        device='mps',
    )[0]

    masks_data = result.masks.data
    names = result.names
    cls = result.boxes.cls

    largest_plants = {}

    for i, mask_data in enumerate(masks_data):
        name = names[int(cls[i])]

        mask_bool = get_mask_bool(mask_data, img)

        area = np.count_nonzero(mask_bool)

        if name not in largest_plants or area > largest_plants[name]['area']:
            largest_plants[name] = {
                'area': area,
                'mask': mask_bool,
            }

        for name, data in largest_plants.items():
            res = np.full_like(img, 255)
            mask = data['mask']
            res[mask] = img[mask]
            cv2.imshow(f'plan: {name}', res)

    cv2.waitKey(0)
    cv2.destroyAllWindows()


start_task2()



# # застосування моделі
# # results -- list з результами для кожного зображення в predict
# results = model.predict(
#     img,
#     # conf=0.5,
#     # iou=0.1
# )
#
# # дістати результати для першого(єдиного) зображення
# result = results[0]
#
# # візуалізація результату
# res_img = result.plot(
#     boxes=True,   # чи показувати рамки(boxes)
#     masks=True,    # чи показувати маски сегментації(boxes)
# )
#
# # маски об'єктів
# masks = result.masks.data
# # print(masks)
# # print(masks.shape)  # (кількість об'єктів, висота, ширина)
#
# # класи об'єктів
# cls = result.boxes.cls
# print(cls)
#
# # назви класів
# names = result.names
# print(names)
#
# # де знаходиться людина
# idx = 0
# # маска людини
# mask = masks[idx]
# # print(mask)
# # print(mask.shape)
#
# # переведення маски у формат opencv
# mask = mask.cpu()   # відключення від графічного процесора
# mask = mask.numpy() # переведення у масив numpy
# mask = mask.astype(np.uint8)   # зміна типу даних
# mask *= 255         # заміна 1 на 255 щоб було видно
#
#
# # print(mask)
# # print(mask.dtype)
# # print(np.unique((mask)))  # унікальні значення в масиві


# відео
# cap = cv2.VideoCapture(0)
#
# # зображення фону
# background_img = cv2.imread('../data/lesson4/canal.png')
# cv2.imshow('background', background_img)
#
# # зміна розміру зображення з фоном
# height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
# width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
#
# background_img = cv2.resize(background_img, (width, height))
#
# while True:
#     success, img = cap.read()
#
#     if not success:
#         break
#
#     if cv2.waitKey(1) & 0xFF == ord('q'):
#         break
#
#     # застосувати модель
#     results = model.predict(img)
#     result = results[0]
#
#     res_img = result.plot()
#
#     # маска
#     masks = result.masks.data
#     mask = masks[0]
#     mask = mask.cpu()
#     mask = mask.numpy()
#     mask = mask.astype(np.uint8)
#     mask *= 255
#
#     # добавити фон
#     mask_bool = mask.astype(bool)
#
#     # заміна пікселів які не людина
#     img[~mask_bool] = background_img[~mask_bool]
#
#     cv2.imshow('res', res_img)
#     cv2.imshow('mask', mask)
#     cv2.imshow('original', img)

    # print(f'{img.shape = }')
    # print(f'{mask.shape = }')
    # print(f'{background_img.shape = }')

# cv2.imshow('mask', mask)
# cv2.imshow('result', res_img)
# cv2.imshow('original', img)
# cv2.waitKey(0)