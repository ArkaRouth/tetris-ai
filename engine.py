def is_valid (board,piece,row,col):
    for dr,dc in piece:
        r = row+dr
        c = col+dc

        if (r >= 20 or r < 0 or c >= 10 or c < 0):
            return False
        if (board[r][c] == 1):
            return False
    return True

def drop_piece(board, piece, col):
    row = 0
    if not is_valid(board, piece, row, col):
        return None  

    while is_valid(board, piece, row + 1, col):
        row += 1

    new_board = [r[:] for r in board]
    for dr, dc in piece:
        new_board[row + dr][col + dc] = 1
    return new_board

def clear_lines(board):
    remaining = [row for row in board if 0 in row]
    cleared = len(board) - len(remaining)
    new_board = [[0] * 10 for _ in range(cleared)] + remaining
    return new_board, cleared

def get_all_afterstates(board, piece_rotations):
    afterstates = []
    for rot_idx, piece in enumerate(piece_rotations):
        for col in range(10):
            dropped = drop_piece(board, piece, col)
            if dropped is None:
                continue
            new_board, cleared = clear_lines(dropped)
            afterstates.append((new_board, cleared, rot_idx, col))
    return afterstates