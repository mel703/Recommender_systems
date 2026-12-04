"""
Сергей Д. (Долганов С. А.), гипотеза Г9: если товар покупают многие, значит, он хороший.

Способ А (сравнить оценки групп): делим оценки по популярности товара —
по числу оценок товара item_n (число оценок заменяет число покупок) — и сравниваем среднюю оценку групп.

Группы по числу оценок товара: до 10, 10–49, 50–199, 200–999, 1000 и больше.

Правило вывода (записано до проверки):
    подтверждена, если средняя оценка в самой популярной группе (1000 и больше)
    выше, чем в самой непопулярной (до 10), хотя бы на 0,1 звезды.
Дополнительно (на вывод не влияет): связь числа оценок товара и его средней оценки
по 9 560 товарам — коэффициент Спирмена.
"""

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from scipy.stats import spearmanr

from common import FIGURES_PATH, compare_groups, load_data

THRESHOLD = 0.1

df = load_data()
labels = ['до 10', '10–49', '50–199', '200–999', '1000 и больше']
df['популярность'] = pd.cut(df['item_n'], [0, 9, 49, 199, 999, np.inf], labels=labels)

table = compare_groups(df, 'популярность')
items_in_group = df.drop_duplicates('item_id').groupby('популярность', observed=True).size()
table['товаров'] = items_in_group
print('Г9: средняя оценка по популярности товара (оценка — единица счёта)')
print(table.to_string())

low = table.loc['до 10', 'средняя оценка']
high = table.loc['1000 и больше', 'средняя оценка']
diff = high - low
print(f'\nСамые популярные товары оценены выше самых непопулярных на {diff:.3f} звезды')
print('Г9:', 'подтверждена' if diff >= THRESHOLD else 'опровергнута')

# дополнительно: по товарам, а не по оценкам
items = df.groupby('item_id').agg(оценок=('rating', 'size'), средняя=('rating', 'mean'))
rho, p_value = spearmanr(items['оценок'], items['средняя'])
items['группа'] = pd.cut(items['оценок'], [0, 9, 49, 199, 999, np.inf], labels=labels)
by_item = items.groupby('группа', observed=True)['средняя'].mean().round(3)
print('\nДополнительно, средняя оценка товара (каждый товар — одна точка) по группам:')
print(by_item.to_string())
print(f'\nДополнительно, по товарам: коэффициент Спирмена между числом оценок и средней оценкой '
      f'= {rho:.3f} (p = {p_value:.2g}, товаров {len(items)})')

# Картинка для слайда
FIGURES_PATH.mkdir(exist_ok=True)
fig, ax = plt.subplots(figsize=(8, 4.5))
x = [f'{g}\n({table.loc[g, "товаров"]} тов.)' for g in table.index]
vals = table['средняя оценка'].to_numpy()
ax.bar(x, vals, color='#2B5CA8')
for i, v in enumerate(vals):
    ax.text(i, v, f'{v:.2f}', ha='center', va='bottom')
ax.set_ylim(3.5, 4.3)
ax.set_xlabel('Сколько оценок у товара')
ax.set_ylabel('Средняя оценка, звёзд (ось от 3,5)')
ax.set_title('Г9: средняя оценка в зависимости от популярности товара')
plt.tight_layout()
plt.savefig(FIGURES_PATH / 'g9_dolganov.png', dpi=150)
plt.close(fig)
print('Картинка: figures/g9_dolganov.png')
