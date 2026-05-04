# Учебник по математике и геометрии для робототехники и беспилотного транспорта

Цель учебника - собрать фундаментальные темы, которые нужны для задач компьютерного зрения и робототехники в беспилотном транспорте: проекции LiDAR-точек на изображения, построение BEV-представлений, многовидовая геометрия, калибровка сенсоров, управление, SLAM и sensor fusion.

## План разделов

1. Линейная алгебра
2. Аналитическая и проективная геометрия
3. Модель камеры и калибровка
4. Multiple view geometry
5. 3D transformations, `SO(3)` и `SE(3)`
6. Оптимизация и least squares
7. Вероятность, шумы и uncertainty
8. LiDAR, point clouds и BEV
9. Sensor fusion и state estimation
10. Deep learning для camera/LiDAR/BEV perception

Первый раздел находится в `linear_algebra/topics.md`.

## Запуск окружения

```bash
conda env create -f environment.yml
conda activate linalg-av
python -m ipykernel install --user --name linalg-av --display-name "Python (linalg-av)"
```
