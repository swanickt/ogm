class FieldProcessingError(Exception):
    """Custom exception for field processing errors."""
    pass

# write a custom exception for unsupported field types in OGM
class UnsupportedFieldTypeError(Exception):
    """Custom exception for unsupported field types in OGM."""

    def __init__(self, field_name: str, annotation: str, reason: str = ""):
        super().__init__(f"Unsupported field type ({annotation}) for field '{field_name}' in OGM ({reason}). Please create an issue at GitHub if it's part of https://docs.pydantic.dev/latest/api/standard_library_types/ and you need this type to be supported.")
