class Tokenizer:

    def __init__(self):

        # Special CTC blank token
        self.blank_token = "_"
        self.blank_id = 0

        # Our complete vocabulary
        self.vocab = "_ABCDEFGHIJKLMNOPQRSTUVWXYZ' "

        # Total number of possible tokens
        self.vocab_size = len(self.vocab)

        # Character to number mapping
        self.char_to_id = {
            char: index
            for index, char in enumerate(self.vocab)
        }

        # Number to character mapping
        self.id_to_char = {
            index: char
            for index, char in enumerate(self.vocab)
        }

    def encode(self, text):

        text = text.upper()

        tokens = []

        for char in text:

            if char not in self.char_to_id or char == self.blank_token:
                raise ValueError(
                    f"Unknown character: {repr(char)}"
                )

            tokens.append(self.char_to_id[char])

        return tokens

    def decode(self, tokens):

        characters = []

        for token in tokens:

            token = int(token)

            if token == self.blank_id:
                continue

            characters.append(self.id_to_char[token])

        return "".join(characters)

    def ctc_decode(self, tokens):

        characters = []

        previous_token = None

        for token in tokens:

            token = int(token)

            if token != previous_token and token != self.blank_id:

                characters.append(
                    self.id_to_char[token]
                )

            previous_token = token

        return "".join(characters)

    def __len__(self):

        return self.vocab_size