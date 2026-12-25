from engine import get_all_afterstates

def extract_features(board, cleared):
    num_rows = len(board)
    num_cols = len(board[0])

    heights = [0] * num_cols
    holes = 0

    for c in range(num_cols):
        seen_block = False
        for r in range(num_rows):
            if board[r][c] == 1:
                if not seen_block:
                    heights[c] = num_rows - r
                    seen_block = True
            elif seen_block:
                holes += 1

    aggregate_height = sum(heights)
    bumpiness = sum(abs(heights[c] - heights[c + 1]) for c in range(num_cols - 1))

    return [aggregate_height, cleared, holes, bumpiness]

def score_board(features, weights):
    # Dot product: w0*height + w1*lines + w2*holes + w3*bumpiness
    return sum(f * w for f, w in zip(features, weights))

def pick_best_move(board, piece_rotations, weights):
    afterstates = get_all_afterstates(board, piece_rotations)
    if not afterstates:
        return None  # Game over (no valid moves)

    best_score = float('-inf')
    best_move = None

    for new_board, cleared, rot_idx, col in afterstates:
        features = extract_features(new_board, cleared)
        score = score_board(features, weights)
        if score > best_score:
            best_score = score
            best_move = (new_board, cleared, rot_idx, col)

    return best_move

def pick_best_move_lookahead(board, curr_rotations, next_rotations, weights):
    curr_afterstates = get_all_afterstates(board, curr_rotations)
    if not curr_afterstates:
        return None  # Game over

    best_score = float('-inf')
    best_move = None

    for curr_board, curr_cleared, curr_rot, curr_col in curr_afterstates:
        # Simulate placing the NEXT piece on top of curr_board
        next_afterstates = get_all_afterstates(curr_board, next_rotations)

        if not next_afterstates:
            # Placing curr_piece here leaves no valid move for next_piece (dead end)
            continue

        for final_board, next_cleared, _, _ in next_afterstates:
            total_cleared = curr_cleared + next_cleared
            features = extract_features(final_board, total_cleared)
            score = score_board(features, weights)

            if score > best_score:
                best_score = score
                # We still only commit to executing the CURRENT piece's move
                best_move = (curr_board, curr_cleared, curr_rot, curr_col)

    return best_move