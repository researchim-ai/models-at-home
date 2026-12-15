"""Lightweight teaching material shared by Studio and exported notebooks."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Guide:
    """Language pairs are (English, Russian). The same lesson ships with the worker."""
    formula: str
    use: tuple[str, str]
    experiment: tuple[str, str]
    diagnostic: tuple[str, str]

    def __post_init__(self):
        if not isinstance(self.formula, str) or not self.formula.strip():
            raise ValueError('Missing guide formula')
        for pair in (self.use, self.experiment, self.diagnostic):
            if (not isinstance(pair, tuple) or len(pair) != 2
                    or not all(isinstance(text, str) and text.strip() for text in pair)):
                raise ValueError('Each guide section requires English and Russian text')

    def localized(self, language):
        i = ('en', 'ru').index(language)
        return dict(formula=self.formula, use=self.use[i], experiment=self.experiment[i],
                    diagnostic=self.diagnostic[i])
