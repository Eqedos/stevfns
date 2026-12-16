import stevfns as st


def test_canvas_escapes_names_and_directs_arrows():
    n = st.Network([8, 9])
    n.add_process('a "press"', inputs={"fruit": 3}, outputs={"juice": st.Arrow(2, 1)})
    dot = n.to_dot()
    assert dot.count("shape=square") == 1
    assert dot.count("shape=circle") == 2
    assert r'label="a \"press\""' in dot
    assert "r0 -> p0;" in dot
    assert 'p0 -> r1 [label="Δt = 1"];' in dot
    expanded = n.to_dot(expanded=True)
    assert expanded.count("shape=square") == 2
    assert expanded.count("shape=circle") == 4
    assert r'label="juice\n10"' in expanded
    assert expanded.count(" -> ") == len(n.expand().edges)
