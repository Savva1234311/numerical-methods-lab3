import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
import matplotlib.pyplot as plt
from plotly.subplots import make_subplots
import plotly.graph_objects as go


rng = np.random.default_rng(67)

A = rng.normal(loc=0.0, scale=1.0, size=1000)
B = rng.uniform(low=-3.0, high=3, size=1000)

c1 = rng.normal(loc=-2.0, scale=0.5, size=500)
c2 = rng.normal(loc=2.0, scale=0.5, size=500)
C = np.concatenate([c1, c2])
rng.shuffle(C)


iris_raw = load_iris(as_frame=True)
df_iris = iris_raw.frame.copy()
df_iris = df_iris.rename(columns={
    'sepal length (cm)': 'sepal_length',
    'sepal width (cm)': 'sepal_width',
    'petal length (cm)': 'petal_length',
    'petal width (cm)': 'petal_width',
    'target': 'species'})
df_iris['species'] = df_iris['species'].map(dict(enumerate(iris_raw.target_names)))

def one():
    np.savez('synthetic_data.npz', A=A, B=B, C=C)
    print("Выборки A, B, C сохранены в файл synthetic_data.npz")

    print("""
--- Подпункт 1.2: Структура датасета Iris ---
Одна строка таблицы представляет одно наблюдение - один измеренный экземпляр цветка ириса (всего 150 растений).
Столбцы:
- sepal_length: длина чашелистика (см)
- sepal_width: ширина чашелистика (см)
- petal_length: длина лепестка (см)
- petal_width: ширина лепестка (см)
- species: биологический вид ириса (setosa, versicolor, virginica)
""")

    print("--- Подпункт 1.3: Первичный осмотр Iris ---")
    print("Первые 5 строк:")
    print(df_iris.head().to_string())

    print(f"\nРазмер таблицы (строки, столбцы): {df_iris.shape}")

    print("\nТипы столбцов:")
    print(df_iris.dtypes.to_string())

    print("\nКоличество пропусков:")
    print(df_iris.isna().sum().to_string())

    print("\nЧисло наблюдений каждого вида:")
    print(df_iris['species'].value_counts().to_string())




def calc_stats(df: pd.DataFrame) -> pd.DataFrame:
    q25 = df.quantile(0.25)
    q75 = df.quantile(0.75)
    xmin = df.min()
    xmax = df.max()

    summary = pd.DataFrame({
        'count': df.count(),
        'min': xmin,
        'max': xmax,
        'mean': df.mean(),
        'median': df.median(),
        'std': df.std(ddof=1),
        'Q_0.25': q25,
        'Q_0.75': q75,
        'R': xmax - xmin,
        'IQR': q75 - q25
    })
    return summary

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)

def two_12():
    df_synth = pd.DataFrame({'A': A, 'B': B, 'C': C})
    iris_num = df_iris[['sepal_length', 'sepal_width', 'petal_length', 'petal_width']]

    stats_synth = calc_stats(df_synth)
    print("--- Сводная таблица для синтетических данных (A, B, C) ---")
    print(stats_synth.round(3))

    stats_iris = calc_stats(iris_num)
    print("\n--- Сводная таблица для числовых признаков Iris ---")
    print(stats_iris.round(3))

    return stats_synth, stats_iris

def two_34():
    petal_by_species = df_iris.groupby('species', as_index=False)['petal_length'].agg(
        ['count', 'mean', 'median', 'std'])

    print("--- Подпункт 3: Характеристики petal_length по видам ирисов ---")
    print(petal_by_species.round(3).to_string(index=False))

    A_sorted = np.sort(A)

    print("\n--- Подпункт 4: Вариационный ряд выборки A ---")
    print("Первые 5 элементов (минимумы):", np.round(A_sorted[:5], 4))
    print("Последние 5 элементов (максимумы):", np.round(A_sorted[-5:], 4))

    stats_synth = calc_stats(pd.DataFrame({'A': A, 'B': B, 'C': C}))
    stats_iris = calc_stats(df_iris[['sepal_length', 'sepal_width', 'petal_length', 'petal_width']])

    max_std_sample = stats_synth['std'].idxmax()
    max_std_val = stats_synth['std'].max()

    max_iqr_feature = stats_iris['IQR'].idxmax()
    max_iqr_val = stats_iris['IQR'].max()

    print(f"\nВыборка с наибольшим стандартным отклонением (std): {max_std_sample} (std = {max_std_val:.3f})")
    print(f"Признак Iris с наибольшим IQR: {max_iqr_feature} (IQR = {max_iqr_val:.3f})")

    return petal_by_species, A_sorted


def three_1():
    samples = [('Выборка A (нормальная)', A),
               ('Выборка B (равномерная)', B),
               ('Выборка C (бимодальная)', C)]

    global_min = min(A.min(), B.min(), C.min())
    global_max = max(A.max(), B.max(), C.max())
    common_bins = np.linspace(global_min, global_max, 21)

    fig_mpl, axes = plt.subplots(nrows=1, ncols=3, figsize=(15, 5), sharey=True)

    for i, (title, data) in enumerate(samples):
        ax = axes[i]
        ax.hist(data, bins=common_bins, color='#61afef', edgecolor='black', alpha=0.8)

        mean_val = np.mean(data)
        median_val = np.median(data)

        ax.axvline(mean_val, color='red', linestyle='--', linewidth=2,
                   label=f'Среднее: {mean_val:.2f}')
        ax.axvline(median_val, color='green', linestyle='-.', linewidth=2,
                   label=f'Медиана: {median_val:.2f}')

        ax.set_title(title)
        ax.set_xlabel('Значение (усл. ед.)')
        ax.grid(axis='y', alpha=0.3)
        ax.legend()

    axes[0].set_ylabel('Число наблюдений')
    fig_mpl.suptitle('Сравнение распределений синтетических выборок A, B и C', fontsize=14)
    plt.tight_layout()
    plt.savefig('plot_3_1_hist_abc.png', dpi=150, bbox_inches='tight')
    plt.close(fig_mpl)


    bin_size = (global_max - global_min) / 20.0

    fig_ply = make_subplots(
        rows=1, cols=3,
        subplot_titles=[s[0] for s in samples],
        shared_yaxes=True)

    for i, (title, data) in enumerate(samples):
        col_idx = i + 1
        mean_val = float(np.mean(data))
        median_val = float(np.median(data))

        fig_ply.add_trace(
            go.Histogram(
                x=data,
                xbins=dict(start=float(global_min), end=float(global_max), size=float(bin_size)),
                marker_color='#61afef',
                marker_line=dict(color='black', width=1),
                name=title,
                showlegend=False
            ),
            row=1, col=col_idx
        )

        fig_ply.add_vline(
            x=mean_val, line_dash='dash', line_color='red',
            annotation_text=f'Mean: {mean_val:.2f}', annotation_position='top left',
            row=1, col=col_idx
        )
        fig_ply.add_vline(
            x=median_val, line_dash='dot', line_color='green',
            annotation_text=f'Median: {median_val:.2f}', annotation_position='top right',
            row=1, col=col_idx
        )
        fig_ply.update_xaxes(title_text='Значение (усл. ед.)', row=1, col=col_idx)

    fig_ply.update_yaxes(title_text='Число наблюдений', row=1, col=1)
    fig_ply.update_layout(
        title_text='Сравнение распределений синтетических выборок A, B и C (Plotly)',
        height=500, width=1300
    )
    fig_ply.write_html('plot_3_1_hist_abc.html', include_plotlyjs=True)
    print("Пункт 3.1 сохранен")

def three_2():
    bins_list = [5, 15, 40]

    c_min, c_max = C.min(), C.max()

    fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(15, 5))

    for i, n_bins in enumerate(bins_list):
        ax = axes[i]

        bin_edges = np.linspace(c_min, c_max, n_bins + 1)

        ax.hist(C, bins=bin_edges, color='#e5c07b', edgecolor='black', alpha=0.85)

        ax.set_title(f'Выборка C: {n_bins} интервалов')
        ax.set_xlabel('Значение (усл. ед.)')
        ax.set_ylabel('Число наблюдений')
        ax.grid(axis='y', linestyle='--', alpha=0.35)

    fig.suptitle('Влияние числа интервалов (bins) на видимость структуры бимодальной выборки C', fontsize=13)

    plt.tight_layout()
    plt.savefig('plot_3_2_bins_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()
    plt.close(fig)

    print("""При 5 интервалах график сильно сглаживается: два отдельных пика сливаются в широкие блоки, а провал в центре около 0 почти незаметен.
             При 15 интервалах оптимально видны два чётких симметричных "колокола" с центрами в -2 и +2 и пустотой между ними.
             При 40 интервалах скопления всё ещё хорошо видны, но из-за узких столбцов появляется случайный "шум" (зубцы и провалы на вершинах).
             Какая особенность сохраняется: при любых настройках сохраняется бимодальность и общий диапазон выборки(примерно от -3.5 до +3.5).""")
    print("Пункт 3.2: сохранён файл plot_3_2_bins_comparison.png")

def three_3():
    counts = df_iris['species'].value_counts()
    species_names = counts.index.tolist()
    values = counts.values
    total = values.sum()

    bar_labels = [f"{cnt} ({cnt / total * 100:.1f}%)" for cnt in values]
    colors = ['#e06c75', '#98c379', '#61afef']

    fig_mpl, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(species_names, values, width=0.55, color=colors, edgecolor='black')

    ax.bar_label(bars, labels=bar_labels, padding=4, fontsize=11)

    ax.set_ylim(0, max(values) * 1.16)
    ax.set_title('Распределение количества растений по видам Iris', fontsize=13)
    ax.set_xlabel('Вид ириса (категория)')
    ax.set_ylabel('Количество растений (шт.)')
    ax.grid(axis='y', linestyle='--', alpha=0.35)

    plt.tight_layout()
    plt.savefig('plot_3_3_bar_species.png', dpi=150, bbox_inches='tight')
    plt.show()
    plt.close(fig_mpl)


    fig_ply = go.Figure(
        data=[
            go.Bar(
                x=species_names,
                y=values,
                text=bar_labels,
                textposition='outside',
                marker_color=colors,
                marker_line=dict(color='black', width=1)
            )
        ]
    )

    fig_ply.update_layout(
        title='Распределение количества растений по видам Iris (Plotly)',
        xaxis_title='Вид ириса (категория)',
        yaxis_title='Количество растений (шт.)',
        yaxis=dict(range=[0, max(values) * 1.18]),
        width=800,
        height=500
    )

    fig_ply.write_html('plot_3_3_bar_species.html', include_plotlyjs=True)
    fig_ply.show()

    print("""Различие столбчатой диаграммы и гистограммы:
    1. Столбчатая диаграмма строится для категориальных (дискретных) признаков: каждый столбец соответствует отдельной категории, столбцы разделены зазорами, а их порядок на оси X условен.
    2. Гистограмма строится для непрерывных числовых признаков: числовая ось разбивается на стыкующиеся интервалы (бины), столбцы стоят вплотную без зазоров, а их порядок строго задан числовой шкалой.""")
    print("Пункт 3.3: сохранены файлы plot_3_3_bar_species.png и plot_3_3_bar_species.html")

def three_4():
    species_order = ['setosa', 'versicolor', 'virginica']
    data_groups = [df_iris[df_iris['species'] == sp]['petal_length'] for sp in species_order]
    colors = ['#e06c75', '#98c379', '#61afef']

    fig, ax = plt.subplots(figsize=(8, 6))

    bp = ax.boxplot(
        data_groups,
        tick_labels=species_order,
        patch_artist=True,
        whis=1.5,
        medianprops=dict(color='black', linewidth=2)
    )

    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.8)

    ax.set_title('Распределение длины лепестка (petal_length) по видам Iris', fontsize=13)
    ax.set_xlabel('Вид ириса')
    ax.set_ylabel('Длина лепестка, petal_length (см)')
    ax.grid(axis='y', linestyle='--', alpha=0.35)

    plt.tight_layout()
    plt.savefig('plot_3_4_boxplot_petal.png', dpi=150, bbox_inches='tight')
    plt.show()
    plt.close(fig)

    print("""Сопоставление ящика с усами со сводной таблицей (пункт 2.3):
    1. Центральные линии внутри ящиков точно совпадают с медианами из таблицы: setosa = 1.50 см, versicolor = 4.35 см, virginica = 5.55 см.
    2. Высота каждого ящика равна интерквартильному размаху (IQR = Q_0.75 - Q_0.25): самый узкий ящик у setosa (малый разброс), более высокие - у versicolor и virginica.
    3. Правило построения усов (Тьюки, whis = 1.5): усы тянутся от границ ящика (Q_0.25 и Q_0.75) до самых крайних наблюдений внутри интервала [Q_0.25 - 1.5*IQR; Q_0.75 + 1.5*IQR]. Точки за пределами усов (например, выбросы у setosa) отображаются отдельно.""")
    print("Пункт 3.4: сохранён файл plot_3_4_boxplot_petal.png")

def three_5():
    species_colors = {
        'setosa': '#e06c75',
        'versicolor': '#98c379',
        'virginica': '#61afef'
    }

    fig_mpl, ax = plt.subplots(figsize=(8, 6))

    for sp, color in species_colors.items():
        subset = df_iris[df_iris['species'] == sp]
        ax.scatter(
            subset['petal_length'],
            subset['petal_width'],
            c=color,
            label=sp,
            alpha=0.85,
            s=55,
            edgecolors='black',
            linewidth=0.6
        )

    ax.set_title('Зависимость ширины лепестка от его длины по видам Iris', fontsize=13)
    ax.set_xlabel('Длина лепестка, petal_length (см)')
    ax.set_ylabel('Ширина лепестка, petal_width (см)')
    ax.grid(True, linestyle='--', alpha=0.35)
    ax.legend(title='Вид ириса')

    plt.tight_layout()
    plt.savefig('plot_3_5_scatter_petal.png', dpi=150, bbox_inches='tight')
    plt.show()
    plt.close(fig_mpl)

    fig_ply = go.Figure()

    for sp, color in species_colors.items():
        subset = df_iris[df_iris['species'] == sp]
        fig_ply.add_trace(
            go.Scatter(
                x=subset['petal_length'],
                y=subset['petal_width'],
                mode='markers',
                name=sp,
                marker=dict(
                    size=9,
                    color=color,
                    opacity=0.85,
                    line=dict(color='black', width=0.8)
                )
            )
        )

    fig_ply.update_layout(
        title='Зависимость ширины лепестка от его длины по видам Iris (Plotly)',
        xaxis_title='Длина лепестка, petal_length (см)',
        yaxis_title='Ширина лепестка, petal_width (см)',
        legend_title='Вид ириса',
        width=850,
        height=600
    )

    fig_ply.write_html('plot_3_5_scatter_petal.html', include_plotlyjs=True)
    fig_ply.show()

    print("""Анализ диаграммы рассеяния petal_length и petal_width:
    1. Вид setosa образует плотный изолированный кластер в левом нижнем углу (petal_length: 1.0-1.9 см, petal_width: 0.1-0.6 см) и полностью отделим от остальных видов.
    2. Виды versicolor и virginica вытянуты вдоль общей возрастающей линии (чем длиннее лепесток, тем он шире) и частично перекрываются на границе в диапазоне petal_length = 4.5-5.1 см и petal_width = 1.4-1.8 см.""")
    print("Пункт 3.5: сохранены файлы plot_3_5_scatter_petal.png и plot_3_5_scatter_petal.html")

def three_6():
    numeric_cols = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
    corr_matrix = df_iris[numeric_cols].corr(method='pearson')

    text_labels = [[f"{val:.2f}" for val in row] for row in corr_matrix.values]

    fig = go.Figure(
        data=go.Heatmap(
            z=corr_matrix.values,
            x=numeric_cols,
            y=numeric_cols,
            zmin=-1,
            zmax=1,
            colorscale='RdBu_r',
            text=text_labels,
            texttemplate='%{text}',
            textfont=dict(size=14),
            colorbar=dict(title='Корреляция (r)')
        )
    )

    fig.update_layout(
        title='Матрица корреляций Пирсона для числовых признаков Iris',
        xaxis_title='Признак (см)',
        yaxis_title='Признак (см)',
        yaxis=dict(autorange='reversed'),
        width=700,
        height=650
    )

    fig.write_html('plot_3_6_corr_heatmap.html', include_plotlyjs=True)
    fig.show()

    print("Пункт 3.6: сохранена интерактивная тепловая карта plot_3_6_corr_heatmap.html")

def three_7():
    numeric_cols = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
    corr_matrix = df_iris[numeric_cols].corr(method='pearson')

    arr = corr_matrix.abs().to_numpy(copy=True)
    np.fill_diagonal(arr, 0.0)
    abs_corr = pd.DataFrame(arr, index=numeric_cols, columns=numeric_cols)

    feat_1, feat_2 = abs_corr.stack().idxmax()
    max_corr_val = corr_matrix.loc[feat_1, feat_2]

    print(f"Пара разных признаков с наибольшим модулем корреляции: {feat_1} и {feat_2}")
    print(f"Коэффициент корреляции Пирсона r = {max_corr_val:.4f} (|r| = {abs(max_corr_val):.4f})")
    print("""Описание видимой связи (по готовому рисунку plot_3_5_scatter_petal.png из пункта 5):
    На диаграмме рассеяния наблюдается очень сильная прямая (положительная) линейная зависимость: с увеличением длины лепестка (petal_length) закономерно и почти пропорционально растёт его ширина (petal_width). Точки всех трёх видов вытянуты вдоль одной восходящей диагонали.""")
    print("Пункт 3.7 выполнен (использован график из пункта 3.5)")

def three_8():
    fig_a, ax_synth = plt.subplots(figsize=(8, 6))
    synth_items = [
        ('A (нормальная)', A, '#e06c75'),
        ('B (равномерная)', B, '#98c379'),
        ('C (бимодальная)', C, '#61afef')
    ]

    for label, arr, color in synth_items:
        x_sorted = np.sort(arr)
        y_ecdf = np.arange(1, len(x_sorted) + 1) / len(x_sorted)
        med_val = np.median(arr)

        ax_synth.step(x_sorted, y_ecdf, where='post', label=f"{label} (med={med_val:.2f})", color=color, linewidth=2)
        ax_synth.axvline(med_val, color=color, linestyle=':', linewidth=1.5)

    ax_synth.axhline(0.5, color='black', linestyle='--', linewidth=1.2, label='Уровень 0.5 (медиана)')
    ax_synth.set_title('Эмпирическая функция распределения: синтетические выборки A, B, C', fontsize=12)
    ax_synth.set_xlabel('Значение признака (усл. ед.)')
    ax_synth.set_ylabel('Накопленная доля наблюдений, F_n(x)')
    ax_synth.grid(True, linestyle='--', alpha=0.35)
    ax_synth.legend(loc='upper left')

    plt.tight_layout()
    plt.savefig('plot_3_8a_ecdf_abc.png', dpi=150, bbox_inches='tight')
    plt.show()
    plt.close(fig_a)

    fig_b, ax_iris = plt.subplots(figsize=(8, 6))
    species_items = [
        ('setosa', '#e06c75'),
        ('versicolor', '#98c379'),
        ('virginica', '#61afef')
    ]

    print("--- Подпункт 3.8(c): Доля растений с petal_length <= 4.0 см ---")
    for sp, color in species_items:
        vals = df_iris[df_iris['species'] == sp]['petal_length'].to_numpy()
        x_sorted = np.sort(vals)
        y_ecdf = np.arange(1, len(x_sorted) + 1) / len(x_sorted)
        med_val = np.median(vals)

        ax_iris.step(x_sorted, y_ecdf, where='post', label=f"{sp} (med={med_val:.2f})", color=color, linewidth=2)
        ax_iris.axvline(med_val, color=color, linestyle=':', linewidth=1.5)

        share_le_4 = (vals <= 4.0).mean()
        print(f"Вид {sp:10s}: доля <= 4 см = {share_le_4:.2f} ({share_le_4 * 100:.0f}%)")

    ax_iris.axhline(0.5, color='black', linestyle='--', linewidth=1.2, label='Уровень 0.5 (медиана)')
    ax_iris.axvline(4.0, color='purple', linestyle='-.', linewidth=1.5, label='Порог 4.0 см')
    ax_iris.set_title('Эмпирическая функция распределения petal_length по видам Iris', fontsize=12)
    ax_iris.set_xlabel('Длина лепестка, petal_length (см)')
    ax_iris.set_ylabel('Накопленная доля наблюдений, F_n(x)')
    ax_iris.grid(True, linestyle='--', alpha=0.35)
    ax_iris.legend(loc='lower right')

    plt.tight_layout()
    plt.savefig('plot_3_8b_ecdf_iris.png', dpi=150, bbox_inches='tight')
    plt.show()
    plt.close(fig_b)

    print("""
--- Выводы к пунктам 3.8(c), (d), (e) ---
1. Оценка доли <= 4 см (пункт c): по графику и точному расчёту для setosa доля равна 1.00 (100% цветков короче 4 см), для versicolor - 0.32 (32%, т.е. 16 из 50), для virginica - 0.00 (0%, все цветки длиннее 4 см).
2. Медианы и уровень 0.5 (пункт d): пунктирные вертикальные линии медиан пересекают соответствующие ступенчатые кривые ровно на горизонтальной отметке 0.5 (при повторяющихся значениях горизонтальный уровень 0.5 проходит внутри вертикального скачка ступеньки).
3. Различия кривых (пункт e):
   - Среди синтетических выборок A, B, C все три кривые пересекаются около медианы 0, но A имеет самый крутой подъём в центре (плотная концентрация около нуля), B растёт строго линейно от -3 до 3, а C имеет пологое "плато" около нуля и два крутых подъёма в -2 и +2 (бимодальность).
   - Среди видов Iris кривая setosa сдвинута сильно влево и поднимается почти вертикально в узком диапазоне 1.0-1.9 см (наименьшие значения и самая высокая плотность). Кривые versicolor (3.0-5.1 см) и virginica (4.5-6.9 см) сдвинуты вправо, более пологие и заметно отличаются от setosa.""")
    print("Пункт 3.8: сохранены отдельные файлы plot_3_8a_ecdf_abc.png и plot_3_8b_ecdf_iris.png")

def four_1():
    print("""--- Подпункт 4.1: Наблюдения о синтетических данных (A, B, C) ---
1. При почти одинаковом центре (mean = 0.00, median = 0.00) у выборок A, B и C принципиально разная форма распределения и разброс:
   - Выборка A имеет унимодальную форму "колокола" с минимальным разбросом (std = 1.003, IQR = 1.356), что подтверждается сводной таблицей 2.1-2.2 и гистограммой plot_3_1_hist_abc.png.
   - Выборка C является бимодальной (два выраженных скопления около -2 и +2 с провалом в нуле) и обладает наибольшим разбросом (std = 2.074, IQR = 4.032), что видно на гистограмме plot_3_1_hist_abc.png, гистограмме с 15 интервалами plot_3_2_bins_comparison.png и плато около нуля на ECDF plot_3_8a_ecdf_abc.png.
2. Выборка B распределена равномерно на отрезке [-3, 3] без выраженного пика в центре (std = 1.730, IQR = 2.999), что подтверждается прямоугольной формой на гистограмме plot_3_1_hist_abc.png и почти прямой линейной ступенчатой линией на ECDF plot_3_8a_ecdf_abc.png.""")


def four_2():
    print("""--- Подпункт 4.2: Наблюдения о датасете Iris ---
1. Различия видов и перекрытие групп (относится к отдельным видам):
   - Вид setosa полностью отделён от остальных по размерам лепестка (petal_length: 1.0-1.9 см, median = 1.50 см; доля цветков <= 4 см равна 100%), тогда как versicolor (median = 4.35 см) и virginica (median = 5.55 см) частично перекрываются в диапазоне petal_length = 4.5-5.1 см. Это подтверждается таблицей 2.3, ящиком с усами plot_3_4_boxplot_petal.png, диаграммой рассеяния plot_3_5_scatter_petal.png и ECDF plot_3_8b_ecdf_iris.png.
2. Связь признаков (относится ко всей объединённой выборке из 150 наблюдений):
   - Длина и ширина лепестка (petal_length и petal_width) имеют самую сильную прямую линейную корреляцию (r = 0.96), что видно на тепловой карте plot_3_6_corr_heatmap.html и диаграмме рассеяния plot_3_5_scatter_petal.png. При этом ширина чашелистика (sepal_width) отрицательно коррелирует с длиной лепестка (r = -0.43) по всей выборке в целом.""")


def four_3():
    print("""--- Подпункт 4.3: Формулировка гипотез для дальнейшего исследования ---
1. Гипотеза 1 (разделимость групп): По признаку длины лепестка (petal_length) три вида ирисов различаются заметнее, чем по ширине чашелистика (sepal_width), поэтому линейный порог по petal_length позволяет безошибочно отделить вид setosa от versicolor и virginica.
2. Гипотеза 2 (внутригрупповая связь и парадокс Симпсона): Отрицательная связь между шириной чашелистика (sepal_width) и длиной лепестка (petal_length) по всей объединённой выборке (r = -0.43) возникает из-за объединения трёх разных видов в одну таблицу, а внутри каждого отдельного вида эта связь может быть положительной.""")


def four_4():
    print("""--- Подпункт 4.4: Основания гипотез и план их дальнейшей проверки ---
1. Для Гипотезы 1:
   - Что навело: наибольший размах IQR = 3.50 см у petal_length против минимального IQR = 0.50 см у sepal_width в сводной таблице 2.1-2.2, а также полное отсутствие пересечения ящика setosa с остальными на plot_3_4_boxplot_petal.png и кривой setosa на ECDF plot_3_8b_ecdf_iris.png.
   - Как проверить дальше: построить ящик с усами (boxplot) и ECDF для sepal_width по видам, а также собрать новые полевые измерения ирисов для проверки порога разделения (например, petal_length < 2.5 см).
2. Для Гипотезы 2:
   - Что навело: отрицательный коэффициент корреляции Пирсона r = -0.43 между sepal_width и petal_length на тепловой карте plot_3_6_corr_heatmap.html, рассчитанный по всей объединённой выборке, при том что у setosa широкие чашелистики и короткие лепестки, а у virginica - наоборот.
   - Как проверить дальше: рассчитать отдельные корреляционные матрицы (разбивку по группам species) и построить диаграмму рассеяния sepal_width от petal_length с раскраской по видам. При этом наблюдаемая корреляция фиксирует только статистическую связь, а не причинно-следственное влияние роста одного органа цветка на другой.""")


petal_sample = df_iris[df_iris['species'] == 'versicolor']['petal_length'].to_numpy()
n_obs = len(petal_sample)
df_boot = pd.DataFrame()


def five_1():
    orig_mean = np.mean(petal_sample)
    orig_median = np.median(petal_sample)

    print("--- Подпункт 5.1: Исходная выборка (versicolor, petal_length) ---")
    print(f"Количество наблюдений n = {n_obs}")
    print(f"Исходное среднее: {orig_mean:.4f} см")
    print(f"Исходная медиана: {orig_median:.4f} см")


def five_2():
    global df_boot
    rng_boot = np.random.default_rng(67)
    n_bootstrap = 1000

    boot_samples = rng_boot.choice(petal_sample, size=(n_bootstrap, n_obs), replace=True)
    boot_means = boot_samples.mean(axis=1)
    boot_medians = np.median(boot_samples, axis=1)

    df_boot = pd.DataFrame({
        'boot_mean': boot_means,
        'boot_median': boot_medians
    })

    print("\n--- Подпункт 5.2: Таблица результатов 1000 бутстреп-выборок (первые 5 строк) ---")
    print(df_boot.head().round(4).to_string(index=False))


def five_3():
    if df_boot.empty:
        five_2()

    orig_mean = np.mean(petal_sample)
    orig_median = np.median(petal_sample)

    fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(13, 5), sharey=True)

    axes[0].hist(df_boot['boot_mean'], bins=20, color='#61afef', edgecolor='black', alpha=0.85)
    axes[0].axvline(orig_mean, color='red', linestyle='--', linewidth=2,
                    label=f'Исходное среднее: {orig_mean:.3f}')
    axes[0].set_title('Распределение бутстреп-средних')
    axes[0].set_xlabel('Средняя длина лепестка (см)')
    axes[0].set_ylabel('Число бутстреп-выборок')
    axes[0].grid(axis='y', linestyle='--', alpha=0.35)
    axes[0].legend()

    axes[1].hist(df_boot['boot_median'], bins=20, color='#98c379', edgecolor='black', alpha=0.85)
    axes[1].axvline(orig_median, color='red', linestyle='--', linewidth=2,
                    label=f'Исходная медиана: {orig_median:.3f}')
    axes[1].set_title('Распределение бутстреп-медиан')
    axes[1].set_xlabel('Медиана длины лепестка (см)')
    axes[1].grid(axis='y', linestyle='--', alpha=0.35)
    axes[1].legend()

    fig.suptitle('Бутстреп-распределения среднего и медианы (versicolor, petal_length, B=1000)', fontsize=13)
    plt.tight_layout()
    plt.savefig('plot_5_3_bootstrap.png', dpi=150, bbox_inches='tight')
    plt.show()
    plt.close(fig)

    print("\nПункт 5.3: сохранён файл plot_5_3_bootstrap.png")


def five_4():
    if df_boot.empty:
        five_2()

    mean_std = df_boot['boot_mean'].std(ddof=1)
    median_std = df_boot['boot_median'].std(ddof=1)
    mean_range = df_boot['boot_mean'].max() - df_boot['boot_mean'].min()
    median_range = df_boot['boot_median'].max() - df_boot['boot_median'].min()

    print(f"""
--- Подпункт 5.4: Сравнение устойчивости среднего и медианы ---
1. Разброс бутстреп-средних: std = {mean_std:.4f} см, размах = {mean_range:.4f} см (плавное непрерывное распределение).
2. Разброс бутстреп-медиан: std = {median_std:.4f} см, размах = {median_range:.4f} см (дискретные скачки между соседними значениями выборки).
3. Вывод: при повторном формировании выборки (бутстрепе) на гладких симметричных данных без выбросов сильнее изменяется медиана (у неё больше стандартное отклонение и размах, так как она зависит только от одного-двух центральных порядковых элементов, тогда как среднее сглаживает колебания по всем n=50 наблюдениям).""")
