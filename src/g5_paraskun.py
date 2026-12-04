"""
Сергей П., гипотеза Г5: стоит ли советовать человеку товары того бренда,
который он уже купил?

Столбец: brand.
Способ Б: смотрим на людей с несколькими покупками. Для каждой пары
«первая покупка → следующая» проверяем, совпал ли бренд.
Сравниваем долю совпадений с той, что получилась бы случайно.

Правило вывода (записано ДО проверки):
    подтверждена, если доля совпадений бренда хотя бы в 1,5 раза выше случайной.
"""

from matplotlib import pyplot as plt

from common import FIGURES_PATH, load_data

FACTOR = 1.5

df = load_data()

# Первая и вторая покупки каждого человека (по времени)
first = df[df['user_order'] == 0].set_index('user_id')['brand']
second = df[df['user_order'] == 1].set_index('user_id')['brand']
pairs = first.to_frame('первая').join(second.rename('вторая'), how='inner')

# Доля пар, где бренд совпал
share = (pairs['первая'] == pairs['вторая']).mean()

# Случайная доля: если бы человек выбирал бренд наугад по его частоте в данных
p = df['brand'].value_counts(normalize=True)
chance = (p ** 2).sum()

print(f'Пар «первая → следующая покупка»: {len(pairs)}')
print(f'Бренд совпал: {share:.1%}')
print(f'Случайно было бы: {chance:.1%}')
print(f'Отношение: {share / chance:.2f} раза')
print('Г5:', 'подтверждена' if share >= FACTOR * chance else 'опровергнута')

# Картинка для слайда
FIGURES_PATH.mkdir(exist_ok=True)
values = [chance * 100, share * 100]
ax = plt.gca()
ax.bar(['случайный выбор', 'реальные покупки'], values, color=['#9CB3D9', '#2B5CA8'])
ax.set_ylabel('Совпадение бренда, %')
ax.set_title('Г5: повторяет ли человек бренд при следующей покупке')
for i, v in enumerate(values):
    ax.text(i, v, f'{v:.1f}%', ha='center', va='bottom')
plt.tight_layout()
plt.savefig(FIGURES_PATH / 'g5_brand.png', dpi=150)
plt.close()
print('Картинка: figures/g5_brand.png')