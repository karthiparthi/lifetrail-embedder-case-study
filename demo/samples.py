"""Generic sample documents (English and Tamil) for the demo. No personal data."""

SAMPLE_DOCS = [
    "The monsoon reached the coast early this year and the rivers rose within a week.",
    "A slow cooker turns cheap cuts of meat tender if you leave it for eight hours.",
    "Kafka keeps messages in partitions, and a consumer group splits those partitions between its members.",
    "Running three times a week for a month made the morning stairs feel easy.",
    "The train was two hours late, so we ate idli at the station and watched the rain.",
    "Rust's ownership rules move memory safety checks from runtime to compile time.",
    "சென்னையில் இன்று காலை முதல் கனமழை பெய்து வருகிறது.",  # heavy rain in Chennai since morning
    "நேற்று மாலை நண்பர்களுடன் கடற்கரைக்குச் சென்றோம்.",  # went to the beach with friends yesterday evening
    "புதிய வேலைக்கான நேர்முகத் தேர்வு நன்றாக நடந்தது.",  # the job interview went well
    "Interest rates went up again, so the loan EMI is higher from next month.",
]

# A long passage for the "worst case document" timing: repeated until the
# tokenizer truncates it at 512 tokens.
LONG_DOC = " ".join(SAMPLE_DOCS * 12)
