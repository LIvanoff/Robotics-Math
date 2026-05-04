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

## Линейная алгебра

### 01. Векторы и координаты

- `linear_algebra/01_vectors_coordinates/notes.md` - конспект с формулами и расчетами.
- `linear_algebra/01_vectors_coordinates/lecture.ipynb` - интерактивная версия лекции с Plotly-графиками.
- `linear_algebra/01_vectors_coordinates/exercises.md` - упражнения.
- `linear_algebra/01_vectors_coordinates/visuals.py` - интерактивные визуализации Plotly.

### 02. Скалярное произведение

- `linear_algebra/02_dot_product/notes.md` - конспект с формулами и расчетами.
- `linear_algebra/02_dot_product/lecture.ipynb` - интерактивная версия лекции с Plotly-графиками.
- `linear_algebra/02_dot_product/exercises.md` - упражнения.
- `linear_algebra/02_dot_product/visuals.py` - интерактивные визуализации Plotly.

### 03. Векторное произведение

- `linear_algebra/03_cross_product/notes.md` - конспект с формулами и расчетами.
- `linear_algebra/03_cross_product/lecture.ipynb` - интерактивная версия лекции с Plotly-графиками.
- `linear_algebra/03_cross_product/exercises.md` - упражнения.
- `linear_algebra/03_cross_product/visuals.py` - интерактивные 3D-визуализации Plotly.

### 04. Матрицы как преобразования

- `linear_algebra/04_matrices_as_transformations/notes.md` - конспект с формулами и расчетами.
- `linear_algebra/04_matrices_as_transformations/lecture.ipynb` - интерактивная версия лекции с Plotly-графиками.
- `linear_algebra/04_matrices_as_transformations/exercises.md` - упражнения.
- `linear_algebra/04_matrices_as_transformations/visuals.py` - интерактивные визуализации Plotly.

### 05. Базисы и смена базиса

- `linear_algebra/05_basis_change/notes.md` - конспект с формулами и расчетами.
- `linear_algebra/05_basis_change/lecture.ipynb` - интерактивная версия лекции с Plotly-графиками.
- `linear_algebra/05_basis_change/exercises.md` - упражнения.
- `linear_algebra/05_basis_change/visuals.py` - интерактивные визуализации Plotly.

### 06. Линейная независимость, ранг и подпространства

- `linear_algebra/06_linear_independence_rank_subspaces/notes.md` - конспект с формулами и расчетами.
- `linear_algebra/06_linear_independence_rank_subspaces/lecture.ipynb` - интерактивная версия лекции с Plotly-графиками.
- `linear_algebra/06_linear_independence_rank_subspaces/exercises.md` - упражнения.
- `linear_algebra/06_linear_independence_rank_subspaces/visuals.py` - интерактивные визуализации Plotly.

### 07. Обратная матрица и псевдообратная

- `linear_algebra/07_inverse_pseudoinverse/notes.md` - конспект с формулами и расчетами.
- `linear_algebra/07_inverse_pseudoinverse/lecture.ipynb` - интерактивная версия лекции с Plotly-графиками.
- `linear_algebra/07_inverse_pseudoinverse/exercises.md` - упражнения.
- `linear_algebra/07_inverse_pseudoinverse/visuals.py` - интерактивные визуализации Plotly.

### 08. Системы линейных уравнений

- `linear_algebra/08_linear_systems/notes.md` - конспект с формулами и расчетами.
- `linear_algebra/08_linear_systems/lecture.ipynb` - интерактивная версия лекции с Plotly-графиками.
- `linear_algebra/08_linear_systems/exercises.md` - упражнения.
- `linear_algebra/08_linear_systems/visuals.py` - интерактивные визуализации Plotly.

### 09. Нормы, расстояния и метрики

- `linear_algebra/09_norms_distances_metrics/notes.md` - конспект с формулами и расчетами.
- `linear_algebra/09_norms_distances_metrics/lecture.ipynb` - интерактивная версия лекции с Plotly-графиками.
- `linear_algebra/09_norms_distances_metrics/exercises.md` - упражнения.
- `linear_algebra/09_norms_distances_metrics/visuals.py` - интерактивные визуализации Plotly.

### 10. Ортогональность и проекции

- `linear_algebra/10_orthogonality_projections/notes.md` - конспект с формулами и расчетами.
- `linear_algebra/10_orthogonality_projections/lecture.ipynb` - интерактивная версия лекции с Plotly-графиками.
- `linear_algebra/10_orthogonality_projections/exercises.md` - упражнения.
- `linear_algebra/10_orthogonality_projections/visuals.py` - интерактивные визуализации Plotly.

### 11. Собственные значения и собственные векторы

- `linear_algebra/11_eigenvalues_eigenvectors/notes.md` - конспект с формулами и расчетами.
- `linear_algebra/11_eigenvalues_eigenvectors/lecture.ipynb` - интерактивная версия лекции с Plotly-графиками.
- `linear_algebra/11_eigenvalues_eigenvectors/exercises.md` - упражнения.
- `linear_algebra/11_eigenvalues_eigenvectors/visuals.py` - интерактивные визуализации Plotly.

### 12. SVD

- `linear_algebra/12_svd/notes.md` - конспект с формулами и расчетами.
- `linear_algebra/12_svd/lecture.ipynb` - интерактивная версия лекции с Plotly-графиками.
- `linear_algebra/12_svd/exercises.md` - упражнения.
- `linear_algebra/12_svd/visuals.py` - интерактивные визуализации Plotly.

Для интерактивных лекций открой нужный `lecture.ipynb` и выбери kernel:

```text
Python (linalg-av)
```

Запуск HTML-визуализаций после активации окружения:

```bash
python linear_algebra/01_vectors_coordinates/visuals.py
python linear_algebra/02_dot_product/visuals.py
python linear_algebra/03_cross_product/visuals.py
python linear_algebra/04_matrices_as_transformations/visuals.py
python linear_algebra/05_basis_change/visuals.py
python linear_algebra/06_linear_independence_rank_subspaces/visuals.py
python linear_algebra/07_inverse_pseudoinverse/visuals.py
python linear_algebra/08_linear_systems/visuals.py
python linear_algebra/09_norms_distances_metrics/visuals.py
python linear_algebra/10_orthogonality_projections/visuals.py
python linear_algebra/11_eigenvalues_eigenvectors/visuals.py
python linear_algebra/12_svd/visuals.py
```

Скрипты не открывают браузер автоматически. Они сохраняют HTML-файлы в папки:

```text
linear_algebra/01_vectors_coordinates/html_visualizations/
linear_algebra/02_dot_product/html_visualizations/
linear_algebra/03_cross_product/html_visualizations/
linear_algebra/04_matrices_as_transformations/html_visualizations/
linear_algebra/05_basis_change/html_visualizations/
linear_algebra/06_linear_independence_rank_subspaces/html_visualizations/
linear_algebra/07_inverse_pseudoinverse/html_visualizations/
linear_algebra/08_linear_systems/html_visualizations/
linear_algebra/09_norms_distances_metrics/html_visualizations/
linear_algebra/10_orthogonality_projections/html_visualizations/
linear_algebra/11_eigenvalues_eigenvectors/html_visualizations/
linear_algebra/12_svd/html_visualizations/
```

После запуска открой нужный `.html` файл в браузере.