class _Cell:
    def __init__(self, value=None):
        self.value = value

class _Sheet:
    def __init__(self):
        self.max_row = 1
        self._cells = {}
    def cell(self, row, column, value=None):
        self.max_row = max(self.max_row, row)
        cell = self._cells.setdefault((row, column), _Cell())
        if value is not None:
            cell.value = value
        return cell

class Workbook:
    def __init__(self):
        self.active = _Sheet()
    def save(self, file_path):
        open(file_path, 'a').close()

def load_workbook(file_path):
    return Workbook()
