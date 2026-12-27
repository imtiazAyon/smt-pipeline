"""
Statistical Machine Translation pipeline.

Implements IBM Model 1 and Model 2 for word alignment via Expectation-Maximization,
phrase extraction from Viterbi alignments, a beam search decoder with n-gram language
model scoring and distortion modeling, and BLEU score evaluation.
"""
from __future__ import annotations

import tqdm

import copy
import dataclasses
import itertools
import math
from collections import Counter
import random
import re

from typing import Iterable, Sequence, Iterator, Tuple, Set
from typing_extensions import Self

START_TOKEN = "<START>"
NULL_TOKEN = "<NULL>"
END_TOKEN = "<END>"
UNOBSERVED_TOKEN = "<UNOBSERVED>"
SMALL_NUMBER = 1e-15


@dataclasses.dataclass(frozen=True, slots=True)
class Phrase:
    translation: Tuple[str, ...]
    log_prob: float


@dataclasses.dataclass(frozen=True, slots=True)
class LanguagePair:
    source: Tuple[str, ...]
    translation: Tuple[str, ...]


################################ General Utilities #####################################
class Utilities:
    @staticmethod
    def get_words(sentence: str) -> Tuple[str, ...]:
        return tuple(re.findall(r"\w+", sentence))

    @staticmethod
    def read_parallel_translation(file1: str, file2: str) -> Tuple[LanguagePair, ...]:
        pairs = []
        with open(file1, "r") as f1, open(file2, "r") as f2:
            for line1, line2 in zip(f1, f2, strict=True):
                pair = LanguagePair(
                    source=Utilities.get_words(line1),
                    translation=Utilities.get_words(line2),
                )
                pairs.append(pair)
        return tuple(pairs)

    @staticmethod
    def read_language_model_corpus(file_path: str) -> Tuple[Tuple[str, ...], ...]:
        corpus = []
        with open(file_path, "r") as file:
            for line in file:
                sentences = tuple(line.strip().split("."))
                for sentence in sentences:
                    corpus.append(Utilities.get_words(sentence))
        return tuple(corpus)

    @staticmethod
    def create_translation_table(
        translation_probabilities: dict[Tuple[str, str], float],
        top_n: int | None = None,
    ) -> dict[Tuple[str, ...], Tuple[Phrase, ...]]:
        translation_table = {}
        for target_word, src_word in translation_probabilities:
            if (target_word,) not in translation_table:
                translation_table[(target_word,)] = []
            if translation_probabilities[(target_word, src_word)] > 0:
                translation_table[(target_word,)].append(
                    Phrase(
                        translation=(src_word,),
                        log_prob=math.log(
                            translation_probabilities[(target_word, src_word)]
                        ),
                    )
                )
        for target_word in translation_table:
            translation_table[target_word].sort(key=lambda x: x.log_prob, reverse=True)
            if top_n:
                translation_table[target_word] = translation_table[target_word][:top_n]
        return translation_table

    @staticmethod
    def combine_alignments(
        alignments_e_f: dict[Tuple[int, int], int],
        alignments_f_e: dict[Tuple[int, int], int],
    ) -> dict[int, Set[Tuple[int, int]]]:
        """Combines two alignments dictionaries into a single dictionary.

        Args:
            alignments_e_f: Alignments from source language (e) to target language (f).
            alignments_f_e: Alignments from target language (f) to source language (e).

        Returns:
            A combined alignments dictionary where each line number maps to a set of
            aligned word indices.

        """
        combined_alignments = {}
        for (line, src_word_idx), target_word_idx in alignments_e_f.items():
            if line not in combined_alignments:
                combined_alignments[line] = set()
            combined_alignments[line].add((target_word_idx, src_word_idx))
        for (line, target_word_idx), src_word_idx in alignments_f_e.items():
            if src_word_idx != 0:  # Skip NULL alignments from the swapping of languages
                combined_alignments[line].add((target_word_idx, src_word_idx))
        return combined_alignments


############################# Phrase Extraction #######################################


################################# Language Model #######################################
class LanguageModel:
    def __init__(self, order: int):
        if order < 2:
            raise ValueError("Language model order must be at least 2")
        self.order = order
        self.model: dict[Tuple[str, ...], float] = {}

    def train(self, sentences: Tuple[Tuple[str, ...], ...]) -> None:
        ngram_counts = self._get_corpus_ngram_counts(sentences)

        ngram_1_counts = {}
        for ngram, counts in ngram_counts.items():
            ngram_1_counts[ngram[:-1]] = counts + ngram_1_counts.get(ngram[:-1], 0)

        self._n_words = self._get_vocabulary_size(ngram_counts)

        # Adding Laplace smoothing
        self.model = {
            ngram: (counts + 1) / (ngram_1_counts[ngram[:-1]] + self._n_words)
            for ngram, counts in ngram_counts.items()
        }

        # Adding maximum likelyhood estimate when the last word of an n-gram is not
        # observed in the training data.
        self.model.update(
            {
                ngram + tuple([UNOBSERVED_TOKEN]): 1 / (counts + self._n_words)
                for ngram, counts in ngram_1_counts.items()
            }
        )

    def calculate_sentence_log_probability(
        self, sentence: Tuple[str, ...], left_pad: str | None = None
    ) -> float:
        if len(sentence) < self.order:
            raise ValueError(
                "The sentence must contain at least as many words as the order of"
                + "the language model"
            )

        log_prob = 0
        for ngram in LanguageModel.get_ngrams(
            sentence, self.order, left_pad_with=left_pad
        ):
            log_prob += math.log(
                self.model.get(
                    ngram,
                    self.model.get(
                        ngram[:-1] + tuple([UNOBSERVED_TOKEN]), SMALL_NUMBER
                    ),
                )
            )

        return log_prob

    def _get_vocabulary_size(self, ngram_counts: dict[Tuple[str, ...], int]) -> int:
        return len(set(word for ngram in ngram_counts for word in ngram))

    def _get_corpus_ngram_counts(
        self, sentences: Tuple[Tuple[str, ...], ...]
    ) -> dict[Tuple[str, ...], int]:
        counts = {}
        for sentence in sentences:
            for ngram in LanguageModel.get_ngrams(
                sentence, self.order, left_pad_with=START_TOKEN
            ):
                counts[ngram] = counts.get(ngram, 0) + 1
        return counts

    @staticmethod
    def get_vocabulary_in_language(sentences: Tuple[Tuple[str, ...]]) -> set[str]:
        return set(word for sentence in sentences for word in sentence)

    @staticmethod
    def get_ngrams(
        sequence: Sequence,
        order: int,
        left_pad_with: str | None = None,
        right_pad_with: str | None = None,
    ) -> Iterator[Tuple]:
        """Generate n-grams from a sequence of items."""
        if order < 1:
            raise ValueError("Order must be at least 1")

        items = iter(sequence)

        if left_pad_with:
            items = itertools.chain((left_pad_with,) * (order - 1), items)

        if right_pad_with:
            items = itertools.chain(items, (right_pad_with,) * (order - 1))

        sequence_copies = itertools.tee(items, order)

        for i, copy_iter in enumerate(sequence_copies):
            for _ in range(i):
                next(copy_iter, None)

        return zip(*sequence_copies)


############################# Translation models #######################################
class IBMModel1:
    def __init__(self, num_iterations: int) -> None:
        self.num_iterations = num_iterations
        self.alignment: dict[Tuple[int, int], int] = {}
        self.translation_probabilities: dict[Tuple[str, str], float] = {}

    def train(
        self, parallel_corpus: Tuple[LanguagePair, ...], swap_languages: bool = False
    ) -> Self:
        for _ in tqdm.tqdm(range(self.num_iterations)):
            # Initialize counts
            count_source_target: dict[Tuple[str, str], float] = {}
            count_source: dict[str, float] = {}

            for line in range(len(parallel_corpus)):
                if swap_languages:
                    source = parallel_corpus[line].translation + (NULL_TOKEN,)
                    target = parallel_corpus[line].source
                else:
                    source = parallel_corpus[line].source + (NULL_TOKEN,)
                    target = parallel_corpus[line].translation

                for i, target_word in enumerate(target):
                    total = 0
                    max_prob = 0
                    for j, src_word in enumerate(source):
                        if (
                            target_word,
                            src_word,
                        ) not in self.translation_probabilities:
                            self.translation_probabilities[(target_word, src_word)] = (
                                random.random()
                            )
                        val = self.translation_probabilities[(target_word, src_word)]
                        if val > max_prob:
                            max_prob = val
                            j_aligned = j
                        total += val
                    self.alignment[(line, j_aligned)] = i
                    for src_word in source:
                        alignment_prob = (
                            self.translation_probabilities[(target_word, src_word)]
                            / total
                        )
                        count_source_target[(target_word, src_word)] = (
                            count_source_target.get((target_word, src_word), 0)
                            + alignment_prob
                        )
                        count_source[src_word] = (
                            count_source.get(src_word, 0) + alignment_prob
                        )

            for target_word, src_word in self.translation_probabilities:
                self.translation_probabilities[(target_word, src_word)] = (
                    count_source_target[(target_word, src_word)]
                    / count_source[src_word]
                )
        return self


class IBMModel2:
    def __init__(self, num_iterations: int) -> None:
        self.num_iterations = num_iterations
        self.alignment: dict[Tuple[int, int], int] = {}
        self.translation_probabilities: dict[Tuple[str, str], float] = {}

    def train(
        self, parallel_corpus: Tuple[LanguagePair, ...], swap_languages: bool = False
    ) -> Self:
        self.translation_probabilities = (
            IBMModel1(2 * self.num_iterations)
            .train(parallel_corpus, swap_languages)
            .translation_probabilities
        )

        q_jilm: dict[Tuple[int, int, int, int], float] = {}

        for _ in tqdm.tqdm(range(self.num_iterations)):
            # Initialize counts
            count_source_target: dict[Tuple[str, str], float] = {}
            count_source: dict[str, float] = {}
            c_jilm: dict[Tuple[int, int, int, int], float] = {}
            c_ilm: dict[Tuple[int, int, int], float] = {}

            for line in range(len(parallel_corpus)):
                if swap_languages:
                    source = parallel_corpus[line].translation + (NULL_TOKEN,)
                    target = parallel_corpus[line].source
                else:
                    source = parallel_corpus[line].source + (NULL_TOKEN,)
                    target = parallel_corpus[line].translation

                l = len(source)
                m = len(target)

                for i, target_word in enumerate(target):
                    total = 0
                    max_prob = 0
                    for j, src_word in enumerate(source):
                        if (j, i, l, m) not in q_jilm:
                            q_jilm[(j, i, l, m)] = random.random()
                        val = (
                            q_jilm[(j, i, l, m)]
                            * self.translation_probabilities[(target_word, src_word)]
                        )
                        if val > max_prob:
                            max_prob = val
                            j_aligned = j
                        total += val
                    self.alignment[(line, j_aligned)] = i

                    for j, src_word in enumerate(source):
                        alignment_prob = (
                            q_jilm[(j, i, l, m)]
                            * self.translation_probabilities[(target_word, src_word)]
                            / total
                        )
                        count_source_target[(target_word, src_word)] = (
                            count_source_target.get((target_word, src_word), 0)
                            + alignment_prob
                        )
                        count_source[src_word] = (
                            count_source.get(src_word, 0) + alignment_prob
                        )
                        c_jilm[(j, i, l, m)] = (
                            c_jilm.get((j, i, l, m), 0) + alignment_prob
                        )
                        c_ilm[(i, l, m)] = c_ilm.get((i, l, m), 0) + alignment_prob
            # Update translation probabilities
            for target_word, src_word in self.translation_probabilities:
                self.translation_probabilities[(target_word, src_word)] = (
                    count_source_target[(target_word, src_word)]
                    / count_source[src_word]
                )

            # Update q_jilm
            for j, i, l, m in q_jilm:
                q_jilm[(j, i, l, m)] = c_jilm[(j, i, l, m)] / c_ilm[(i, l, m)]

        return self


class PhraseBasedModel:
    def __init__(
        self,
        parallel_corpus: Tuple[LanguagePair, ...],
        alignments: dict[Tuple[int, int], int],
        alignments_swap: dict[Tuple[int, int], int],
    ):
        self.parallel_corpus = parallel_corpus
        self.alignments = alignments
        self.alignments_swap = alignments_swap

    def extract_phrases(self) -> list[LanguagePair]:
        combined_alignments = self.combine_alignments()
        phrases = []
        for pair in self.parallel_corpus:
            source_sentence = pair.source
            target_sentence = pair.translation
            aligned_positions = combined_alignments.keys()
            phrases.extend(
                self.extract_phrases_from_sentence(
                    source_sentence, target_sentence, aligned_positions
                )
            )
        return phrases

    def extract_phrases_from_sentence(
        self,
        source_sentence: Tuple[str, ...],
        target_sentence: Tuple[str, ...],
        aligned_positions: Iterable[int],
    ) -> list[LanguagePair]:
        phrases = []
        start = None
        end = None
        for i in range(len(source_sentence)):
            if i in aligned_positions:
                if start is None:
                    start = i
                end = i
            else:
                if start is not None:
                    phrases.append(
                        LanguagePair(
                            source_sentence[start : end + 1],
                            target_sentence[start : end + 1],
                        )
                    )
                    start = None
                    end = None
        if start is not None:
            phrases.append(
                LanguagePair(
                    source_sentence[start : end + 1], target_sentence[start : end + 1]
                )
            )
        return phrases


# # Example usage
# alignments1 = {0: 0, 1: 1, 2: 2, 3: 3}
# alignments2 = {0: 0, 1: 1, 2: 3, 3: 2}
# parallel_corpus = [
#     LanguagePair(('I', 'love', 'GitHub'), ('Ich', 'liebe', 'GitHub')),
#     LanguagePair(('Python', 'is', 'awesome'), ('Python', 'ist', 'genial'))
# ]
# model = PhraseBasedModel(parallel_corpus, alignments1, alignments2)
# phrases = model.extract_phrases()
# print(phrases)


############################# Decoder algorithms #######################################
class Hypothesis:
    def __init__(
        self,
        end_words: Tuple[str, ...],
        translated_positions: list[bool],
        translation_score: float = 0.0,
        translated_phrase: LanguagePair | None = None,
        phrase_end_position: int = 0,
        previous_hypothesis: Hypothesis | None = None,
    ):
        self.end_words = end_words
        self.translated_positions = translated_positions
        self.score = translation_score
        self.translated_phrase = translated_phrase
        self.phrase_end_position = phrase_end_position
        self.previous_hypothesis = previous_hypothesis

    @property
    def total_translated_words(self) -> int:
        return sum(self.translated_positions)

    def translation_so_far(self) -> list[LanguagePair]:
        translation = []
        self.__build_translation(self, translation)
        return translation

    def untranslated_spans(self) -> list[Tuple[int, int]]:
        untranslated_spans = []
        start = 0
        sentence_length = len(self.translated_positions)
        # each untranslated span must end in one of the translated_positions
        while start < sentence_length:
            end = start
            while end < sentence_length and not self.translated_positions[end]:
                end += 1
            if start < end:
                untranslated_spans.append((start, end))
            start = end + 1

        return untranslated_spans

    def __build_translation(self, hypothesis: Hypothesis, output: list[LanguagePair]):
        if hypothesis.previous_hypothesis is None:
            return
        self.__build_translation(hypothesis.previous_hypothesis, output)
        if hypothesis.translated_phrase:
            output.append(hypothesis.translated_phrase)

    def __eq__(self, __value: object) -> bool:
        if not isinstance(__value, type(self)):
            raise NotImplementedError(
                f"Equality comparison not implemented between {type(self)} and {type(__value)}"
            )

        if (self.translated_positions == __value.translated_positions) and (
            self.end_words == __value.end_words
        ):
            return True
        return False


class Beam:
    def __init__(self, beam_size: int, beam_width: float) -> None:
        if beam_size < 1:
            raise ValueError("Beam size must be at least 1")
        self.beam_size = beam_size
        self.beam_width = beam_width
        self.translations: list[Hypothesis] = []

    def add(self, new_translation: Hypothesis) -> None:
        """Adds a new translation to the list of translations."""
        added = False
        if new_translation in self.translations:
            idx = self.translations.index(new_translation)
            if new_translation.score > self.translations[idx].score:
                self.translations[idx] = new_translation
                added = True
            return  # No need to add the new translation

        if not added:
            added = self._try_to_add(new_translation)

        if added:
            self._threshold_prune()

    def _try_to_add(self, new_translation: Hypothesis) -> bool:
        """Tries to add a new translation to the list of translations."""
        if len(self.translations) < self.beam_size:
            self.translations.append(new_translation)
            return True
        elif self.translations[-1].score < new_translation.score:
            self.translations[-1] = new_translation
            return True
        return False

    def _threshold_prune(self) -> None:
        """Prunes translations based on a threshold.

        This method sorts the translations based on their log probabilities in
        descending order. It then removes translations from the list until the
        difference between the maximum log probabilities and the log probabilities of
        the last translation is greater than the beam width.
        """
        self.translations.sort(key=lambda x: x.score, reverse=True)
        max_score = self.translations[0].score
        while max_score - self.translations[-1].score > self.beam_width:
            self.translations.pop()

    def __iter__(self):
        return iter(self.translations)

    def __contains__(self, translation: Hypothesis) -> bool:
        return translation in self.translations


class BeamSearchDecoder:
    def __init__(
        self,
        language_model: LanguageModel,
        translation_table: dict[Tuple[str, ...], Tuple[Phrase, ...]],
        beam_size: int = 20,
        beam_width: float = 0.1,
        distortion_factor: float = 0.5,
        word_penalty: float = 0.0,
    ) -> None:
        self.language_model = language_model
        self.translation_table = translation_table
        self.beam_size = beam_size
        if beam_width < 0:
            raise ValueError("Beam width must be a positive number")
        self.beam_width = beam_width
        if distortion_factor < 0 or distortion_factor > 1:
            raise ValueError("Distortion factor must be between 0 and 1")
        self._log_distortion_factor = math.log(distortion_factor)
        self.word_penalty = word_penalty

    def get_best_translation(self) -> str:
        translation = self.top_translations[0].translation_so_far()
        return " ".join(" ".join(phrase.translation) for phrase in translation)

    def get_translations(self) -> list[str]:
        translations = []
        for translation in self.top_translations:
            translations.append(
                " ".join(
                    " ".join(phrase.translation)
                    for phrase in translation.translation_so_far()
                )
            )
        return translations

    def translate(self, sentence: str, top_n: int = 5) -> None:
        source_sentence = Utilities.get_words(sentence)
        sentence_length = len(source_sentence)
        beams = [
            Beam(self.beam_size, self.beam_width) for _ in range(sentence_length + 1)
        ]

        self._add_translation_to_stack(
            Hypothesis(
                end_words=tuple([START_TOKEN] * (self.language_model.order - 1)),
                translated_positions=[False] * sentence_length,
            ),
            beams,
        )

        possible_phrases = self._find_all_phrases(source_sentence)
        for beam in beams:
            for current_translation in beam:
                possible_expansions = BeamSearchDecoder._get_valid_phrases(
                    possible_phrases, current_translation
                )
                for phrase_start, phrase_end in possible_expansions:
                    source_phrase = source_sentence[phrase_start:phrase_end]
                    for translation_option in self.translation_table[source_phrase]:
                        translation_score = self.translation_score(
                            current_translation,
                            translation_option,
                            phrase_start,
                        )

                        translated_positions = (
                            BeamSearchDecoder._update_translated_positions(
                                current_translation.translated_positions,
                                (phrase_start, phrase_end),
                            )
                        )

                        end_words = BeamSearchDecoder._update_end_words(
                            current_translation,
                            translation_option.translation,
                            self.language_model.order,
                        )
                        new_translation = Hypothesis(
                            end_words=end_words,
                            translated_positions=translated_positions,
                            translated_phrase=LanguagePair(
                                source=source_phrase,
                                translation=translation_option.translation,
                            ),
                            phrase_end_position=phrase_end,
                            translation_score=translation_score,
                            previous_hypothesis=current_translation,
                        )

                        self._add_translation_to_stack(new_translation, beams)

        self.top_translations = beams[-1].translations[:top_n]

    def _find_all_phrases(self, source_sentence: Tuple[str, ...]) -> list[list[int]]:
        """
        Find all phrases from the list of known phrase in the given source sentence.

        Args:
            source_sentence: The source sentence to find phrases in.

        Returns:
            A list of lists, where each inner list contains the indices of the words
                that form a phrase.
        """
        sentence_length = len(source_sentence)
        phrases = [[] for _ in range(sentence_length)]
        for i in range(sentence_length):
            for j in range(i, sentence_length):
                phrase = tuple(source_sentence[i : j + 1])
                if phrase in self.translation_table:
                    phrases[i].append(j + 1)
        return phrases

    def translation_score(
        self,
        current_translation: Hypothesis,
        possible_expansion: Phrase,
        src_phrase_start: int,
    ):
        """Calculate the score of expanding ``hypothesis`` with ``translation_option``"""
        score = current_translation.score
        score += possible_expansion.log_prob
        score += self.language_model.calculate_sentence_log_probability(
            current_translation.end_words + possible_expansion.translation,
            left_pad=None,
        )
        score += self.distortion_score(current_translation, src_phrase_start)
        score -= self.word_penalty * len(possible_expansion.translation)
        return score

    def distortion_score(self, hypothesis: Hypothesis, next_phrase_start: int) -> float:
        distortion_distance = next_phrase_start - hypothesis.phrase_end_position
        return abs(distortion_distance) * self._log_distortion_factor

    def _add_translation_to_stack(
        self, new_translation: Hypothesis, beams: list[Beam]
    ) -> None:
        stack_number = new_translation.total_translated_words
        beams[stack_number].add(new_translation)

    @staticmethod
    def _get_valid_phrases(
        identified_phrases: list[list[int]], translation: Hypothesis
    ) -> list[Tuple[int, int]]:
        untranslated_spans = translation.untranslated_spans()
        valid_phrases = []
        for start, end in untranslated_spans:
            for phrase_end in identified_phrases[start]:
                if phrase_end <= end:
                    valid_phrases.append((start, phrase_end))
        return valid_phrases

    @staticmethod
    def _update_translated_positions(
        previous_positions: list[bool], phrase_span: Tuple[int, int]
    ) -> list[bool]:
        """List of positions in the source sentence of words already translated."""
        translated_positions = copy.deepcopy(previous_positions)
        for i in range(phrase_span[0], phrase_span[1]):
            translated_positions[i] = True

        return translated_positions

    @staticmethod
    def _update_end_words(
        current_translation: Hypothesis,
        translated_phrase: Tuple[str, ...],
        order: int,
    ) -> Tuple[str, ...]:
        end_words = current_translation.end_words + translated_phrase

        return end_words[-(order - 1) :]


############# Evaluation Metrics ##########################################


def compute_bleu_score(
    reference_translations,
    machine_translations,
    weights=(0.25, 0.25, 0.25, 0.25),
):
    """
    Calculate a single corpus-level BLEU score, (aka system-level BLEU).

    This function calculates the BLEU score, which is a metric for evaluating the
    quality of machine translations. It takes a set of reference translations and their
    corresponding machine translations as input. Instead of averaging the sentence-level
    BLEU scores (macro-average precision), the function uses micro-average precision by
    summing the numerators and denominators for each hypothesis-reference pair before
    the division.

    Args:
        reference_translations: A list of reference translations.
        machine_translations: A list of machine translations.
        weights: Weights for the n-gram orders.

    Returns:
        The corpus-level BLEU score.

    Example:
        >>> reference_translations = [['the cat is on the mat'], ['there is a cat on the mat']]
        >>> machine_translations = [['the the the the the the the']]
        >>> compute_bleu_score(reference_translations, machine_translations)
        0.2857
    """
    p_numerators = Counter()  # Key = ngram order, and value = no. of ngram matches.
    p_denominators = Counter()  # Key = ngram order, and value = no. of ngram in ref.
    trans_lengths, ref_lengths = 0, 0

    assert len(reference_translations) == len(
        machine_translations
    ), "The number of machine_translation and their reference should be the same "

    metric_order = len(weights)

    for reference_tr, machine_tr in zip(reference_translations, machine_translations):
        # For each order of ngram, calculate the numerator and
        # denominator for the corpus-level modified precision.
        for ngram in range(1, metric_order + 1):
            numerator, denominator = get_translation_quality_counts(
                reference_tr, machine_tr, ngram
            )
            p_numerators[ngram] += numerator
            p_denominators[ngram] += denominator

        # Adds sentence lengths to the corpus-level machine and reference counts.
        trans_lengths += len(machine_tr)
        ref_lengths += len(reference_tr)

    # Returns 0 if there's no matching n-grams
    if any(count == 0 for ngram, count in p_numerators.items()):
        return 0

    # Collects the various precision values for the different ngram orders.
    p_n = [
        p_numerators[ngram] / p_denominators[ngram]
        for ngram in range(1, metric_order + 1)
    ]

    s = (w_i * math.log(p_i) for w_i, p_i in zip(weights, p_n) if p_i > 0)
    brevity_penalty = min(1, trans_lengths / ref_lengths)
    return brevity_penalty * math.exp(math.fsum(s))


def get_translation_quality_counts(
    reference_tr: list[str], machine_tr: list[str], n: int
) -> Tuple[int, int]:
    """
    Calculate counts n-gram precision.

    The modified n-gram precision is used to avoid high-precision translations that
    duplicate high-frequency words. It considers a reference word exhausted after a
    matching hypothesis word is identified.

    Args:
        reference_tr: The reference translation.
        machine_tr: The machine translation.
        n: The order of the n-gram.

    Returns:
        The numerator and denominator of the modified precision.

    Example:
        >>> reference = 'the cat is on the mat'.split()
        >>> machine_tr = 'the the the the the the the'.split()
        >>> get_translation_quality_counts(reference, machine_tr, n=1)
        (2, 7)
    """
    mach_counts = (
        Counter(LanguageModel.get_ngrams(machine_tr, n))
        if len(machine_tr) >= n
        else Counter()
    )
    ref_counts = (
        Counter(LanguageModel.get_ngrams(reference_tr, n))
        if len(reference_tr) >= n
        else Counter()
    )

    # Assign the intersection between hypothesis and reference counts.
    clipped_counts = {
        ngram: min(count, ref_counts.get(ngram, 0))
        for ngram, count in mach_counts.items()
    }

    matched_ngrams_counts = sum(clipped_counts.values())
    tot_ngrams_count = sum(mach_counts.values())

    return matched_ngrams_counts, tot_ngrams_count
