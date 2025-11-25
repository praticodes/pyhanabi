""" This file defines a ProxyConverter class that takes a Human Proxy Game State
and converts it to an IntAI game representation.

To use this class, we can simply initialize a ProxyConverter with the observation_space, legal_moves, and
controlling agent number returned available from the ProxyAPI; and then call the various methods to extract
the information needed to run the IntAI agent.

Note: For now, the ProxyConverter only supports 3P Games.
"""
import numpy as np

from utils import Action, Color, initial_knowledge, hint_color, hint_rank

# Define constants for overall hanabi game
NUM_PLAYERS = 3
COLORS = [Color.RED, Color.YELLOW, Color.GREEN, Color.WHITE, Color.BLUE]
RANK_COUNTS = [(1, 3), (2, 2), (3, 2), (4, 2), (5, 1)]
RANKS = [1, 2, 3, 4, 5]
HAND_SIZE = 5
NUM_CARD_TYPES = len(COLORS) * len(RANKS)

# Define constants for observation space hint tokens: this is 8 bits that encode the number of tokens left
HINT_TOKEN_START = 325
HINT_TOKEN_END = 333

# Define constants for observation space revealed card information
# This is 35 bits for each of the five cards assumed to be in a player's hand.
# The first five bits encode color; the next five encode rank;
# and the final 25 encode AI belief probabilities for each of the 25 color-rank combinations being the card identity.
REVEALED_INFO_START = 431
REVEALED_CARD_INFO_SIZE = 35
NUM_COLOR_HINT_BITS = 5
NUM_RANK_HINT_BITS = 5
AI_BELIEF_STATE_SIZE = 25

# Define constants for observation space discard info: this is a one-hot-encoding over all 50 cards
DISCARD_START = 336
DISCARD_END = 386

# Define constants for observation space firework (played card) information
# Indicates start and end of five bits of information encoding the highest rank  played of each firework color.
FIREWORK_RANGES = { Color.RED: (300, 305),
                    Color.YELLOW: (305, 310),
                    Color.GREEN: (310, 315),
                    Color.WHITE: (315, 320),
                    Color.BLUE: (320, 325) }


class ProxyConverter:

    def __init__(self, obs: list[int], legal_moves: list[int], controlling: int):
        self.obs = obs
        self.legal_moves = legal_moves
        self.controlling = controlling
        self.num_players = NUM_PLAYERS

    def get_valid_actions(self) -> list[Action]:
        """ Return a list of valid_actions expected in the Intentional AI game representation,
        extracted from the Proxy Game legal_moves.
        """
        # Initialize a list of valid Action objects
        valid_actions = []

        # Indices 0-4: Discard card 0-4
        for i in range(5):
            if self.legal_moves[i] == 1:
                valid_actions.append(Action(Action.ActionType.DISCARD, cnr=i))

        # Indices 5-9: Play card 0-4
        for i in range(5):
            if self.legal_moves[i + 5] == 1:
                valid_actions.append(Action(Action.ActionType.PLAY, cnr=i))

        # Define colors and ranks used to interpret hints
        colors = [Color.RED, Color.YELLOW, Color.GREEN, Color.WHITE, Color.BLUE]
        ranks = [1, 2, 3, 4, 5]

        # Hints for Player +1
        next_player = (self.controlling + 1) % self.num_players
        # Color hints (indices 10-14)
        for i in range(5):
            if self.legal_moves[i + 10] == 1:
                valid_actions.append(Action(Action.ActionType.HINT_COLOR, pnr=next_player, col=colors[i]))
        # Rank hints (indices 15-19)
        for i in range(5):
            if self.legal_moves[i + 15] == 1:
                valid_actions.append(Action(Action.ActionType.HINT_NUMBER, pnr=next_player, num=ranks[i]))

        # Hints for Player +2
        subsequent_player = (self.controlling + 2) % self.num_players
        # Color hints (indices 20-24)
        for i in range(5):
            if self.legal_moves[i + 20] == 1:
                valid_actions.append(Action(Action.ActionType.HINT_COLOR, pnr=subsequent_player, col=colors[i]))
        # Rank hints (indices 25-29)
        for i in range(5):
            if self.legal_moves[i + 25] == 1:
                valid_actions.append(Action(Action.ActionType.HINT_NUMBER, pnr=subsequent_player, num=ranks[i]))

        return valid_actions

    def get_knowledge(self) -> list[list[list[list[int]]]]:
        """ Return the knowledge matrix expected in the Intentional AI game representation,
        extracted from Proxy Game observations.

        Mote: The extracted knowledge implicitly infers negative information. See Implmenentation Notes.

        Implementation Notes:
        The revealed information section of the observation space consists of 5 bits that one-hot-encode the color
        of each card, and 5 bits that one-hot-encode the rank of each card. The next 25 bits are from the AI,
        representing AI-perceived likelihoods of the card in question being each of the 25 color-rank combinations.
        When the AI-perceived likelihood is zero, we assume this is because the AI recognized a negative hint, as that
        is the only way to confidently assign a card type with a zero probability.
        """
        # Initialize the multidimensional knowledge matrix
        knowledge = [[] for _ in range(self.num_players)]

        # Create a map to go from indices to card identities: both color and rank
        card_identity_map = [(color, rank) for color in COLORS for rank in RANKS]
        other_player_hands = {}

        # Extract hand for the next player
        pnr_next = (self.controlling + 1) % self.num_players
        other_player_hands[pnr_next] = []

        for card_idx in range(HAND_SIZE):
            start = card_idx * NUM_CARD_TYPES
            end = start + NUM_CARD_TYPES
            card_vector = self.obs[start:end]
            if np.sum(card_vector) > 0:
                identity_index = np.argmax(card_vector)
                other_player_hands[pnr_next].append(card_identity_map[identity_index])

        # Extract hand for the subsequent player
        pnr_subsequent = (self.controlling + 2) % self.num_players
        other_player_hands[pnr_subsequent] = []

        for card_idx in range(HAND_SIZE):
            start = (HAND_SIZE * NUM_CARD_TYPES) + (card_idx * NUM_CARD_TYPES)
            end = start + NUM_CARD_TYPES
            card_vector = self.obs[start:end]
            if np.sum(card_vector) > 0:
                identity_index = np.argmax(card_vector)
                other_player_hands[pnr_subsequent].append(card_identity_map[identity_index])

        # Loop through all players to build their initial knowledge structures
        for player_num in range(self.num_players):
            if player_num == self.controlling:
                # For the current player, knowledge is partial, based on hints: extract knowledge
                player_knowledge = []
                for card_num in range(HAND_SIZE):
                    # Start with a fresh slate of all possibilities
                    card_knowledge = initial_knowledge()

                    # Location of this card's "Revealed Info" in the observation vector
                    knowledge_start_idx = REVEALED_INFO_START + (card_num * REVEALED_CARD_INFO_SIZE)

                    # Apply color hint if one exists
                    color_hint_vec = self.obs[knowledge_start_idx: knowledge_start_idx + NUM_COLOR_HINT_BITS]
                    if np.sum(color_hint_vec) > 0:
                        color_idx = np.argmax(color_hint_vec)
                        card_knowledge = hint_color(card_knowledge, COLORS[color_idx], True)

                    # Apply rank hint if one exists
                    rank_hint_vec = self.obs[
                        knowledge_start_idx + NUM_COLOR_HINT_BITS: knowledge_start_idx + NUM_RANK_HINT_BITS * 2
                    ]
                    if np.sum(rank_hint_vec) > 0:
                        rank_idx = np.argmax(rank_hint_vec)
                        card_knowledge = hint_rank(card_knowledge, RANKS[rank_idx], True)

                    # Get AI beliefs for the card identity
                    belief_state_start = knowledge_start_idx + NUM_COLOR_HINT_BITS + NUM_RANK_HINT_BITS
                    belief_vector = self.obs[belief_state_start: belief_state_start + AI_BELIEF_STATE_SIZE]

                    for i, probability in enumerate(belief_vector):
                        if probability == 0:
                            # This identity is considered impossible by the AI: assume due to implied "negative" hint.
                            impossible_color, impossible_rank = card_identity_map[i]
                            color_idx = COLORS.index(impossible_color)
                            rank_idx = RANKS.index(impossible_rank)
                            # Set this possibility to 0 in our logical knowledge
                            card_knowledge[color_idx][rank_idx] = 0

                    player_knowledge.append(card_knowledge)
                knowledge[player_num] = player_knowledge
            else:
                # For other players, knowledge is certain: populate knowledge
                knowledge[player_num] = other_player_hands[player_num]

        # Refine all Knowledge with the global game state to ensure a fuller picture

        # Get all cards that are verifiably out of the deck
        played = self.get_played_cards()
        discarded = self.get_discarded_cards()
        used_cards = played + discarded

        # Calculate the count of each card identity remaining in the deck
        remaining_counts = {}
        for color in COLORS:
            remaining_counts[color] = {}
            for rank, count in RANK_COUNTS:
                remaining_counts[color][rank] = count

        for color, rank in used_cards:
            if rank in remaining_counts.get(color, {}):
                remaining_counts[color][rank] -= 1

        # Iterate through the entire knowledge structure and prune impossible options
        for player_num in range(self.num_players):
            for card_num in range(len(knowledge[player_num])):
                for color_idx, color in enumerate(COLORS):
                    for rank_idx, rank in enumerate(RANKS):
                        current_possibility = knowledge[player_num][card_num][color_idx][rank_idx]
                        remaining_count = remaining_counts[color][rank]

                        # A card can't be possible if none of its type are left in the deck.
                        # Also, the number of possibilities can't exceed the number remaining.
                        if current_possibility > remaining_count:
                            knowledge[player_num][card_num][color_idx][rank_idx] = remaining_count

        return knowledge

    def get_played_cards(self) -> list[tuple[Color, int]]:
        """ Return the played cards in the game, extracted from the Proxy Game observations.
        """
        # Initialize a list of played cards
        played_cards = []

        for color, (start_idx, end_idx) in FIREWORK_RANGES.items():
            # Get the firework state for the current color
            firework_vector = self.obs[start_idx:end_idx]

            # Get the highest rank played for that color based on the sum of the unary-encoded firework vector
            highest_rank_played = int(np.sum(firework_vector))

            # Infer played cards of the color based on the highest played card
            for rank in range(1, highest_rank_played + 1):
                played_cards.append((color, rank))

        return played_cards

    def get_discarded_cards(self) -> list[tuple[Color, int]]:
        """ Return the discard cards in the trash, extracted from the Proxy Game observations.
        """
        # Initialize all discarded cards
        discarded_cards = []

        # Get the vector of discards
        discard_vector = self.obs[DISCARD_START:DISCARD_END]

        # Turn the vector into a list of discarded cards
        card_map = []
        for color in COLORS:
            for rank, count in RANK_COUNTS:
                for _ in range(count):
                    card_map.append((color, rank))

        # Add all discarded card mappings to the list of discarded cards
        for i, is_discarded in enumerate(discard_vector):
            if is_discarded == 1:
                discarded_cards.append(card_map[i])

        return discarded_cards

    def get_num_hints(self) -> int:
        """ Return the number of hint tokens remaining,
         extracted from the Proxy Game observations.
        """
        # The eight indices between HINT_TOKEN_START and HINT_TOKEN_END - 1 inclusive each represent the
        # presence of a hint token: summing them therefore yields the total number of hint tokens.
        return int(np.sum(self.obs[HINT_TOKEN_START:HINT_TOKEN_END]))

    def get_board(self) -> list[tuple[Color, int]]:
        """ Return the board that stores the highest rank of each card type that has been played,
        extracted from the Proxy Game observations.
        """
        # Initialize a list to store the board state
        board = []

        for color, (start_idx, end_idx) in FIREWORK_RANGES.items():
            # Get the firework state for the current color
            firework_vector = self.obs[start_idx:end_idx]

            # Get the highest rank played for that color based on the sum of the unary-encoded firework vector
            highest_rank_played = int(np.sum(firework_vector))

            # Append the color and its highest played rank to the board list
            board.append((color, highest_rank_played))

        return board

    def get_hands(self) -> list[list[tuple[Color, int]]]:
        """ Return the hands of each player, from the perspective of the current player.
        Extracted from the Proxy Game observations.
        """
        # Create a map to go from indices to card identities: both color and rank
        card_identity_map = [(color, rank) for color in COLORS for rank in RANKS]

        # Initialize all player's hands
        current_player = []
        next_player = []
        subsequent_player = []

        # Extract next player's hands
        for card_index in range(HAND_SIZE):
            # Get the start and end of the info for the current card in the hand
            start_idx = card_index * NUM_CARD_TYPES
            end_idx = start_idx + NUM_CARD_TYPES

            # Extract the vector for the current card in the hand
            card_vector = self.obs[start_idx:end_idx]

            # Find the index of the '1' in the one-hot vector: tells us which of the card types it is.
            # But first double check there even is a card in the slot
            if np.sum(card_vector) > 0:
                identity_index = np.argmax(card_vector)
                next_player.append(card_identity_map[identity_index])

        # Extract subsequent player's hands
        for card_index in range(HAND_SIZE):
            # Offset start index by the bits used to represent the first player's hand; then get current card indicies
            first_player_hand_bits = HAND_SIZE * NUM_CARD_TYPES
            start_idx = first_player_hand_bits + (card_index * NUM_CARD_TYPES)
            end_idx = start_idx + NUM_CARD_TYPES

            # Extract the vector for the current card in the hand
            card_vector = self.obs[start_idx:end_idx]

            # Find the index of the '1' in the one-hot vector: tells us which of the card types it is.
            # But first double check there even is a card in the slot
            if np.sum(card_vector) > 0:
                identity_index = np.argmax(card_vector)
                subsequent_player.append(card_identity_map[identity_index])

        return [current_player, next_player, subsequent_player]

    def get_player_number(self) -> int:
        """ Return the zero-based index of the current player.
        """
        return self.controlling
