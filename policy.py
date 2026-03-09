"""Baseline policy — deliberately naive. Just average recent sales."""

BASE = {'roses': 25, 'tulips': 20, 'orchids': 8, 'sunflowers': 15, 'lilies': 18}

def compute_order(day, product, sales_history, order_history):
    if len(sales_history) < 3:
        return BASE[product]
    window = sales_history[-7:]
    return max(1, int(round(sum(window) / len(window))))
