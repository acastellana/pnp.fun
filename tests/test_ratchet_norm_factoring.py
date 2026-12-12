"""Check the norm-identity polynomial algebra and fail-closed gates."""

from types import SimpleNamespace

import z3

from ratchet.norm_factoring import (
    HALF,
    LANE_MAX,
    MAX_PRODUCTS_PER_SUMMAND,
    Q,
    _convolution_products,
    padd,
    patom,
    pconst,
    pmul,
    prove_norm_identity,
    pscale,
)
from ratchet.range_factoring import _flag_pair, _range_candidates


def test_biased_lane_identity_by_coefficients():
    # y*(12288-y) + centred_square(x) == 6144**2 modulo c**2 == c,
    # where y = x + 6144 - 12289*c and the centred square is
    # ((12289-x)*c + (1-c)*x)**2 expanded over the same atoms.
    x = patom(('lane', 1028))
    c = patom(('ind', ('gt_lane', 1028, HALF)))
    y = padd(x, padd(pconst(HALF), pscale(c, -Q)))
    middle = pmul(y, padd(pconst(LANE_MAX), pscale(y, -1)))
    centred = padd(pmul(c, pconst(Q * Q)), padd(pscale(pmul(c, x), -2 * Q),
                                       pmul(x, x)))
    # centred as written is x**2 + c*(12289**2 - 2*12289*x); the
    # reference expansion has exactly this form.
    identity = padd(middle, padd(centred, pconst(-HALF * HALF)))
    assert not identity


def test_packed_flag_pair_shape():
    good = z3.BitVecVal(2 ** 256 - 2, 256)
    bad = z3.BitVecVal(2 ** 256 - 1, 256)
    left = z3.If(z3.Bool('range_ok'), good, bad)
    right = z3.If(z3.ULE(z3.BitVec('total', 256), 34034726), good, bad)
    word = ~(left | right)
    assert _flag_pair(word) == (left, right)
    # Wrong flag values are not the packed gate.
    zero, one = z3.BitVecVal(0, 256), z3.BitVecVal(1, 256)
    wrong = ~(z3.If(z3.Bool('a'), zero, one) | z3.If(z3.Bool('b'), zero, one))
    assert _flag_pair(wrong) is None


def test_shared_reversal_summand_shape():
    # The shared-reversal candidate sums the even- and odd-lane packed
    # products before one extraction.  Recognition is exact: one to
    # MAX_PRODUCTS_PER_SUMMAND products are accepted (the no-carry
    # coefficient bound 3 * 8 * 12288**2 < 2**32), anything else is
    # rejected and leaves the formula to the existing decision path.
    assert MAX_PRODUCTS_PER_SUMMAND * 8 * LANE_MAX ** 2 < 2 ** 32
    assert (MAX_PRODUCTS_PER_SUMMAND + 1) * 8 * LANE_MAX ** 2 >= 2 ** 32
    factors = [z3.BitVec(name, 256) for name in 'abcdefghi']
    products = [factors[2 * i] * factors[2 * i + 1] for i in range(4)]

    def summand(body, hi=255, lo=224):
        return z3.Concat(z3.BitVecVal(0, 224), z3.Extract(hi, lo, body))

    assert _convolution_products(summand(products[0])) == [
        (factors[0], factors[1])]
    assert _convolution_products(summand(products[0] + products[1])) == [
        (factors[0], factors[1]), (factors[2], factors[3])]
    assert len(_convolution_products(
        summand(products[0] + products[1] + products[2]))) == 3
    # Four products could carry between 32-bit fields: rejected.
    assert _convolution_products(
        summand(products[0] + products[1] + products[2] + products[3])) is None
    # A non-product addend is not a convolution summand.
    assert _convolution_products(
        summand(products[0] + z3.BitVecVal(1, 256))) is None
    assert _convolution_products(summand(factors[0])) is None
    # Only the middle-coefficient extraction is recognised.
    assert _convolution_products(
        summand(products[0] + products[1], hi=223, lo=192)) is None


def test_norm_proof_fails_closed_on_unrecognised_outcomes():
    word = z3.BitVecVal(1, 256)
    outcome = SimpleNamespace(ret=[(word, i) for i in range(32)], path=[])
    assert not prove_norm_identity(outcome, outcome)


if __name__ == '__main__':
    test_biased_lane_identity_by_coefficients()
    test_packed_flag_pair_shape()
    test_shared_reversal_summand_shape()
    test_norm_proof_fails_closed_on_unrecognised_outcomes()
    print('4 norm factoring regression tests passed')
