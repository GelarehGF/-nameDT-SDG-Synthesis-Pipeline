# Contributing

Thank you for your interest in the DT-SDG Research Pipeline. Because this is an active academic research project, contribution conventions differ from typical open-source projects.

## For Co-authors and Collaborators

If you're collaborating on a derivative paper or extending the pipeline:

1. **Discuss first**: Contact the lead author before opening a pull request. Coordination on analytical direction is essential to avoid divergent results.
2. **Branch naming**: Use `<initials>/<short-description>`. Example: `gf/temporal-analysis`.
3. **Commits**: Reference the relevant finding ID (e.g., A1, D6) in commit messages when extending findings.
4. **Documentation**: Update `CHANGELOG.md` for any analytical addition. Update `docs/MODULE_MAP.md` if adding a new module.
5. **Tests**: If your contribution adds a hypothesis test or statistical inference, include a reproducibility check that verifies expected outcomes against fixed seeds.

## For External Researchers

External contributions are welcome for:

- **Bug reports**: Open an issue with the module name, error message, and minimal reproduction steps.
- **Documentation improvements**: Pull requests welcome for typos, clarifications, or additional examples.
- **Pipeline extensions**: Discuss in an issue first before implementing.

We don't currently accept external contributions to the analytical findings (Modules 04–09) without prior coordination, as findings affect published work.

## Code Style

- **Python**: PEP 8 + Black formatting (line length 100)
- **Docstrings**: Google style
- **Type hints**: Encouraged for new functions
- **Imports**: Standard library, third-party, local (separated by blank line)

Example function:

```python
def compute_stakeholder_centrality(
    network: nx.Graph,
    seed: int = 42,
) -> dict[str, float]:
    """Compute eigenvector centrality for each stakeholder node.

    Args:
        network: Stakeholder co-occurrence network.
        seed: Random seed for reproducibility.

    Returns:
        Dictionary mapping stakeholder name to centrality score.

    Raises:
        ValueError: If network has no stakeholder nodes.
    """
    ...
```

## Issue Templates

When opening an issue, please use one of these templates:

### Bug report
```
**Module**: <module name>
**Module version**: <e.g., v1.0.0>
**Python version**: <e.g., 3.11.5>
**Operating system**: <e.g., macOS 14 Apple Silicon>

**Description**:
<What happened?>

**Expected behavior**:
<What should have happened?>

**Steps to reproduce**:
1. ...
2. ...
3. ...

**Error message / stack trace**:
```

### Feature request
```
**Module(s) affected**: <e.g., Module 09 government analysis>
**Purpose**: <Why is this needed?>
**Proposed approach**: <How would it be implemented?>
**Empirical evidence**: <What findings would this address?>
```

### Methodological question
```
**Topic**: <e.g., embedding model choice>
**Current approach**: <What does the pipeline do?>
**Question**: <What would you change and why?>
**Expected impact on findings**: <Which findings might shift?>
```

## Pre-registration Boundaries

The stakeholder analysis (Modules 07, 08) is pre-registered. Changes to:

- Hypotheses H1–H4
- Threshold τ=0.45
- 15-category ontology
- 30% benchmark in H1

require **explicit amendment to the pre-registration** before implementation. Open an issue to discuss before submitting any PR that touches these.

## Code of Conduct

This project follows standard academic norms:

- Constructive criticism on methodology is welcome
- Personal attacks or harassment of contributors are not tolerated
- Disagreements on findings should be resolved through new analysis, not edited findings
- Acknowledgement is expected for contributions, however small

## License

By contributing, you agree that your contributions will be licensed under the MIT License (see `LICENSE`).

## Contact

For coordination on the synthesis paper and derivative work, contact the lead author directly. For general questions, open a GitHub discussion or issue.
