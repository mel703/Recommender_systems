"""
Сергей Д. (Долганов С. А.), гипотеза Г8: разочарованный покупатель реже возвращается за новой покупкой.

Способ А (сравнить группы): делим покупателей по первой оценке и сравниваем
долю вернувшихся — это то же сравнение групп, но вместо средней оценки берём
среднее по признаку «вернулся» (1 — да, 0 — нет).

Как считаем:
    первая покупка — оценка с user_order == 0;
    «вернулся» — у человека есть вторая оценка на более позднюю дату, не позже
    чем через 365 дней после первой;
    берём только тех, чья первая оценка поставлена не позже чем за 365 дней до конца данных
    (иначе у недавних покупателей просто не было времени вернуться);
    людей, поставивших в первый день несколько оценок, не берём: непонятно, какая из них «первая».
Группы: разочарованные — первая оценка 1–2, довольные — 4–5 (оценка 3 показана отдельно).

Правило вывода (записано до проверки):
    подтверждена, если доля вернувшихся среди разочарованных меньше,
    чем среди довольных, хотя бы на 1 процентный пункт.
"""

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from scipy.stats import norm

from common import FIGURES_PATH, load_data

THRESHOLD = 0.01      # 1 процентный пункт
WINDOW_DAYS = 365     # за сколько дней должен вернуться

df = load_data()
last_day = df['date'].max()

first = df[df['user_order'] == 0].set_index('user_id')
first_day_count = df.merge(first[['date']], left_on='user_id', right_index=True, suffixes=('', '_first'))
first_day_count = first_day_count[first_day_count['date'] == first_day_count['date_first']]
same_day = first_day_count.groupby('user_id').size()
single_start = same_day[same_day == 1].index           # одна оценка в первый день

users = first.loc[first.index.isin(single_start), ['date', 'rating']].rename(
    columns={'date': 'первая_дата', 'rating': 'первая_оценка'})
users['первая_оценка'] = users['первая_оценка'].astype(int)
n_multi = first.index.difference(single_start).size
users = users[users['первая_дата'] <= last_day - pd.Timedelta(days=WINDOW_DAYS)]

# дата следующей оценки на более позднюю дату
later = df.merge(users[['первая_дата']], left_on='user_id', right_index=True)
later = later[later['date'] > later['первая_дата']]
next_date = later.groupby('user_id')['date'].min()
users['следующая_дата'] = next_date
users['вернулся'] = ((users['следующая_дата'] - users['первая_дата']).dt.days <= WINDOW_DAYS).astype(int)

print(f'Г8: покупателей всего {df["user_id"].nunique()}, в проверке {len(users)}')
print(f'    (исключены: {n_multi} с несколькими оценками в первый день и те, у кого первая оценка позже '
      f'{last_day - pd.Timedelta(days=WINDOW_DAYS):%d.%m.%Y})')

table = users.groupby('первая_оценка')['вернулся'].agg(['count', 'sum', 'mean'])
table.columns = ['покупателей', 'вернулось', 'доля_вернувшихся']
table['доля_вернувшихся'] = table['доля_вернувшихся'].round(4)
print('\nДоля вернувшихся по первой оценке:')
print(table.to_string())

sad = users[users['первая_оценка'] <= 2]['вернулся']
happy = users[users['первая_оценка'] >= 4]['вернулся']
p_sad, p_happy = sad.mean(), happy.mean()
pooled = (sad.sum() + happy.sum()) / (len(sad) + len(happy))
z = (p_happy - p_sad) / np.sqrt(pooled * (1 - pooled) * (1 / len(sad) + 1 / len(happy)))
p_value = 2 * (1 - norm.cdf(abs(z)))

print(f'\nРазочарованные (1–2): {len(sad)} чел., вернулись {p_sad:.2%}')
print(f'Довольные (4–5):      {len(happy)} чел., вернулись {p_happy:.2%}')
diff = p_happy - p_sad
print(f'Разница: {diff * 100:.2f} п. п. (z = {z:.2f}, p = {p_value:.4f})')
print('Г8:', 'подтверждена' if diff >= THRESHOLD else 'опровергнута')

# Картинка для слайда
FIGURES_PATH.mkdir(exist_ok=True)
fig, ax = plt.subplots(figsize=(8, 4.5))
colors = ['#C0504D', '#C0504D', '#9CB3D9', '#2B5CA8', '#2B5CA8']
values = table['доля_вернувшихся'] * 100
ax.bar(table.index.astype(str), values, color=colors)
for i, v in enumerate(values):
    ax.text(i, v, f'{v:.1f}%', ha='center', va='bottom')
ax.set_xlabel('Первая оценка покупателя, звёзд')
ax.set_ylabel('Вернулись за год, % покупателей')
ax.set_title('Г8: вернулся ли покупатель после первой покупки')
plt.tight_layout()
plt.savefig(FIGURES_PATH / 'g8_dolganov.png', dpi=150)
plt.close(fig)
print('Картинка: figures/g8_dolganov.png')
