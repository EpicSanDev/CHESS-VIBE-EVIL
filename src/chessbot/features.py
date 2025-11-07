from __future__ import annotations

from typing import Iterable

import numpy as np
import chess


PIECE_PLANES = 12  # 6 piece types * 2 colors
ATTACK_PLANES = 2  # white/black attack maps
PLANE_COUNT = PIECE_PLANES + ATTACK_PLANES
BOARD_SQUARES = 64
EXTRA_FEATURES = 19  # metadata + king safety, mobility, passed pawns
FEATURE_DIM = PLANE_COUNT * BOARD_SQUARES + EXTRA_FEATURES

_PIECE_TO_PLANE = {
    (chess.PAWN, chess.WHITE): 0,
    (chess.KNIGHT, chess.WHITE): 1,
    (chess.BISHOP, chess.WHITE): 2,
    (chess.ROOK, chess.WHITE): 3,
    (chess.QUEEN, chess.WHITE): 4,
    (chess.KING, chess.WHITE): 5,
    (chess.PAWN, chess.BLACK): 6,
    (chess.KNIGHT, chess.BLACK): 7,
    (chess.BISHOP, chess.BLACK): 8,
    (chess.ROOK, chess.BLACK): 9,
    (chess.QUEEN, chess.BLACK): 10,
    (chess.KING, chess.BLACK): 11,
}

_PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 2_000,
}
_MAX_SIDE_MATERIAL = (
    8 * _PIECE_VALUES[chess.PAWN]
    + 2 * _PIECE_VALUES[chess.KNIGHT]
    + 2 * _PIECE_VALUES[chess.BISHOP]
    + 2 * _PIECE_VALUES[chess.ROOK]
    + _PIECE_VALUES[chess.QUEEN]
    + _PIECE_VALUES[chess.KING]
)
_MAX_TOTAL_MATERIAL = 2 * _MAX_SIDE_MATERIAL


def encode_board(board: chess.Board) -> np.ndarray:
    """
    Convert a chess.Board into a flat float32 vector of length FEATURE_DIM.

    Layout:
      - 12 occupancy planes (piece type * color)
      - 2 attack planes (white, black)
      - 19 scalar features:
          * side to move
          * castling rights (white/black, king/queen side)
          * normalized halfmove/fullmove counters
          * normalized material balance and total material
          * check indicator, generic draw claim flag, threefold flag, insuff. material
          * king ring pressure for white/black
          * passed pawn fractions for white/black
          * mobility (legal move counts) for white/black
    """

    features = np.zeros(FEATURE_DIM, dtype=np.float32)
    offset = 0

    offset, white_material, black_material = _encode_piece_planes(board, features, offset)
    white_attacks = _attack_mask(board, chess.WHITE)
    black_attacks = _attack_mask(board, chess.BLACK)
    offset = _encode_attack_planes(features, offset, white_attacks, black_attacks)
    _encode_scalar_features(
        board,
        features,
        offset,
        white_material,
        black_material,
        white_attacks,
        black_attacks,
    )
    return features


def batch_encode(boards: Iterable[chess.Board]) -> np.ndarray:
    return np.stack([encode_board(board) for board in boards], axis=0)


def _encode_piece_planes(
    board: chess.Board,
    features: np.ndarray,
    offset: int,
) -> tuple[int, float, float]:
    white_material = 0.0
    black_material = 0.0
    for square, piece in board.piece_map().items():
        plane = _PIECE_TO_PLANE[(piece.piece_type, piece.color)]
        idx = plane * BOARD_SQUARES + square
        features[offset + idx] = 1.0
        value = _PIECE_VALUES[piece.piece_type]
        if piece.color == chess.WHITE:
            white_material += value
        else:
            black_material += value
    return offset + PIECE_PLANES * BOARD_SQUARES, white_material, black_material


def _encode_attack_planes(
    features: np.ndarray,
    offset: int,
    white_attacks: int,
    black_attacks: int,
) -> int:
    _write_bitboard_plane(features, offset, white_attacks)
    _write_bitboard_plane(features, offset + BOARD_SQUARES, black_attacks)
    return offset + ATTACK_PLANES * BOARD_SQUARES


def _encode_scalar_features(
    board: chess.Board,
    features: np.ndarray,
    offset: int,
    white_material: float,
    black_material: float,
    white_attacks: int,
    black_attacks: int,
) -> None:
    features[offset + 0] = 1.0 if board.turn == chess.WHITE else 0.0
    features[offset + 1] = 1.0 if board.has_kingside_castling_rights(chess.WHITE) else 0.0
    features[offset + 2] = 1.0 if board.has_queenside_castling_rights(chess.WHITE) else 0.0
    features[offset + 3] = 1.0 if board.has_kingside_castling_rights(chess.BLACK) else 0.0
    features[offset + 4] = 1.0 if board.has_queenside_castling_rights(chess.BLACK) else 0.0
    features[offset + 5] = min(board.halfmove_clock / 100.0, 1.0)
    features[offset + 6] = min(board.fullmove_number / 200.0, 1.0)

    material_balance = (white_material - black_material) / _MAX_SIDE_MATERIAL
    total_material = (white_material + black_material) / _MAX_TOTAL_MATERIAL
    features[offset + 7] = float(np.clip(material_balance, -1.0, 1.0))
    features[offset + 8] = float(np.clip(total_material, 0.0, 1.0))
    features[offset + 9] = 1.0 if board.is_check() else 0.0
    features[offset + 10] = 1.0 if board.can_claim_draw() else 0.0
    features[offset + 11] = 1.0 if board.can_claim_threefold_repetition() else 0.0
    features[offset + 12] = 1.0 if board.is_insufficient_material() else 0.0

    features[offset + 13] = _king_ring_pressure(board.king(chess.WHITE), black_attacks)
    features[offset + 14] = _king_ring_pressure(board.king(chess.BLACK), white_attacks)

    features[offset + 15] = _count_passed_pawns(board, chess.WHITE) / 8.0
    features[offset + 16] = _count_passed_pawns(board, chess.BLACK) / 8.0

    features[offset + 17] = _normalized_mobility(board, chess.WHITE)
    features[offset + 18] = _normalized_mobility(board, chess.BLACK)


def _attack_mask(board: chess.Board, color: chess.Color) -> int:
    mask = 0
    for square in chess.SquareSet(board.occupied_co[color]):
        mask |= board.attacks_mask(square)
    return mask


def _write_bitboard_plane(features: np.ndarray, offset: int, mask: int) -> None:
    for square in chess.SquareSet(mask):
        features[offset + square] = 1.0


def _king_ring_pressure(king_square: int | None, attackers_mask: int) -> float:
    if king_square is None:
        return 0.0
    ring = chess.BB_KING_ATTACKS[king_square] | chess.BB_SQUARES[king_square]
    attacked = chess.popcount(ring & attackers_mask)
    return min(attacked / 8.0, 1.0)


def _count_passed_pawns(board: chess.Board, color: chess.Color) -> int:
    pawns = board.pieces(chess.PAWN, color)
    if not pawns:
        return 0
    enemy_mask = board.pieces_mask(chess.PAWN, not color)
    count = 0
    for pawn_square in pawns:
        if _is_passed_pawn(pawn_square, color, enemy_mask):
            count += 1
    return count


def _is_passed_pawn(square: int, color: chess.Color, enemy_mask: int) -> bool:
    if enemy_mask == 0:
        return True
    file_idx = chess.square_file(square)
    rank_iter = (
        range(chess.square_rank(square) + 1, 8)
        if color == chess.WHITE
        else range(chess.square_rank(square) - 1, -1, -1)
    )
    span = 0
    for rank in rank_iter:
        for file_delta in (-1, 0, 1):
            file_to_check = file_idx + file_delta
            if not (0 <= file_to_check < 8):
                continue
            target = chess.square(file_to_check, rank)
            span |= chess.BB_SQUARES[target]
    return (span & enemy_mask) == 0


def _normalized_mobility(board: chess.Board, color: chess.Color) -> float:
    count = _legal_move_count(board, color)
    return min(count / 80.0, 1.0)


def _legal_move_count(board: chess.Board, color: chess.Color) -> int:
    if board.turn == color:
        return board.legal_moves.count()
    clone = board.copy(stack=False)
    clone.turn = color
    return clone.legal_moves.count()
