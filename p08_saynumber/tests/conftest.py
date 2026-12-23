"""One thread for every test: small models gain nothing from more, and the machine is shared."""
from p08_saynumber import cap_threads

cap_threads(1)
