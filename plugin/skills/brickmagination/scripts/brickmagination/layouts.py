"""Page layouts the instruction booklet offers."""

DEFAULT_STEPS_PER_PAGE = 4
# steps per page -> (columns, rows, step number font, part cell width, part row height, count font)
LAYOUTS = {1: (1, 1, 120, 200, 240, 34), 2: (1, 2, 90, 160, 180, 30), 4: (2, 2, 62, 108, 118, 26),
           6: (2, 3, 56, 100, 108, 24), 8: (2, 4, 50, 100, 96, 22)}
