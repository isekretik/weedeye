"""Система непересекающихся множеств (DSU, union-find), написанная с нуля.

Структура хранится в двух обычных списках Python (parent, rank): никаких
dict / set / готовых контейнеров. Элементы — целые числа 0..n-1.

Используются обе классические оптимизации:
    сжатие путей (path compression) — при find все вершины пути
        переподвешиваются прямо к корню (итеративно, без рекурсии);
    объединение по рангу (union by rank) — корень более низкого дерева
        подвешивается к корню более высокого.

Сложность (m операций find/union над n элементами):
    с обеими оптимизациями — O(alpha(n)) амортизированно на операцию, где
    alpha — обратная функция Аккермана (<= 4 на практике), то есть m
    операций стоят почти O(m). Без них одна операция может стоить O(n).
Память: O(n) (два списка по n чисел).
"""


class DSU:
    """Система непересекающихся множеств на элементах 0..n-1."""

    def __init__(self, n: int):
        if n < 0:
            raise ValueError("n должно быть неотрицательным")
        self.n = n
        self.parent = list(range(n))
        self.rank = [0] * n
        self.count = n  # текущее число множеств

    def find(self, x: int) -> int:
        """Корень множества, содержащего x, со сжатием пути."""
        parent = self.parent
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            nxt = parent[x]
            parent[x] = root
            x = nxt
        return root

    def union(self, a: int, b: int) -> bool:
        """Объединить множества a и b по рангу. True, если они были разными."""
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        rank = self.rank
        if rank[ra] < rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if rank[ra] == rank[rb]:
            rank[ra] += 1
        self.count -= 1
        return True

    def connected(self, a: int, b: int) -> bool:
        """Лежат ли a и b в одном множестве."""
        return self.find(a) == self.find(b)
