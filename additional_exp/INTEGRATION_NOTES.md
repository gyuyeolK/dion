% =============================================================================
% INTEGRATION NOTES for appendix_H_ef21_powersgd.tex
% =============================================================================
%
% This file lists the changes needed to integrate the new appendix into the
% existing iclr2026_conference.tex Dion+ paper. Apply these in order.
%
% =============================================================================
% (1) PREAMBLE: add three macros after the existing \newcommand block
% =============================================================================

% Add these lines after line ~75 of iclr2026_conference.tex
% (where the existing \newcommand and \DeclareMathOperator block lives):

\newcommand{\PowerSGD}{\textsc{PowerSGD}}
\newcommand{\EFMuon}{\textsc{EF21-Muon}}
\DeclareMathOperator{\Span}{span}

% Note: \sin\Theta is used inline as \|\sin\Theta(\cdot,\cdot)\|, no operator
% needed; we kept it inline for readability.

% =============================================================================
% (2) BIBLIOGRAPHY: confirm citations exist
% =============================================================================
%
% The new appendix cites:
%   - \citep{gruntkowska2025error}   -- already cited in main body, OK
%   - \citep{golub2013matrix}        -- NEW: Golub & Van Loan, Matrix Computations 4ed.
%   - \citep{bhatia1997matrix}       -- NEW: Bhatia, Matrix Analysis (GTM 169)
%   - \citep{cutkosky2020momentum}   -- already cited in EF21-Muon; check Dion+ bib
%   - \citep{fatkhullin2023momentum} -- already cited in EF21-Muon; check Dion+ bib
%   - \citep{kovalev2025muon}        -- already cited in Dion+ main body, OK
%   - \citep{lihong2025muon}         -- already cited in Dion+ main body, OK
%
% Add to iclr2026_conference.bib (only the two truly new ones):

@book{golub2013matrix,
  title={Matrix Computations},
  author={Golub, Gene H. and Van Loan, Charles F.},
  edition={4},
  publisher={Johns Hopkins University Press},
  year={2013}
}

@book{bhatia1997matrix,
  title={Matrix Analysis},
  author={Bhatia, Rajendra},
  series={Graduate Texts in Mathematics},
  volume={169},
  publisher={Springer},
  year={1997}
}

% If not already in Dion+'s bib (check first), also add:

@inproceedings{cutkosky2020momentum,
  title={Momentum improves normalized {SGD}},
  author={Cutkosky, Ashok and Mehta, Harsh},
  booktitle={International Conference on Machine Learning},
  pages={2260--2268},
  year={2020},
  organization={PMLR}
}

@inproceedings{fatkhullin2023momentum,
  title={Momentum provably improves error feedback!},
  author={Fatkhullin, Ilyas and Tyurin, Alexander and Richt{\'a}rik, Peter},
  booktitle={Advances in Neural Information Processing Systems},
  volume={36},
  pages={76444--76495},
  year={2023}
}

% =============================================================================
% (3) MAIN TEXT: add forward reference in conclusion
% =============================================================================
%
% The current main paper says in Section~\ref{sec:conclusion}:
%
%   "The bulk of this advantage comes from compressed gradient sync, an
%    effect that neither framework currently covers and that we identify
%    as the natural target for follow-up convergence theory along EF21-Muon
%    lines."
%
% Replace with:

The bulk of this advantage comes from compressed gradient sync, an effect that
neither of the two main-body frameworks (Pillars~1 and~2) covers. Appendix~\ref{app:ef21-powersgd} executes the follow-up extension we identified --- combining Pillar~2's inexact-oracle framing with an EF21-style error-feedback recursion on a state-dependent PowerSGD-style contractive compressor --- and proves the resulting non-convex stationarity bound at two levels of generality: a deterministic $O(1/K)$ rate (Theorem~\ref{thm:ef21-psgd-rate}) and a stochastic + momentum $O(K^{-1/4})$ rate (Theorem~\ref{thm:ef21-psgd-stoch}) with all constants tracked. The same admissibility-style gap that limits Pillar~2 on attention shapes also limits the EF21-PowerSGD analysis there; we measure both and discuss the practical implications (most importantly, an EF21 error-feedback buffer cost that partially offsets the headline memory advantage; see Appendix~\ref{app:ef21-powersgd:threats}).

% =============================================================================
% (4) FILE INCLUSION: at the end of iclr2026_conference.tex
% =============================================================================
%
% Add this line just BEFORE \end{document}:

\input{appendix_H_ef21_powersgd}

% =============================================================================
% (5) FIGURES: two new placeholder figures referenced in the new appendix
% =============================================================================
%
% The new appendix references two figure files that do not yet exist:
%   - appendix_H_alpha_distribution.png    (histogram of alpha across shapes)
%   - appendix_H_epsilon_trajectory.png    (subspace tracking trajectory)
%
% These need to be generated by the measurement script described in
% Section~\ref{app:ef21-powersgd:setup}. Until then, you can replace the
% \includegraphics commands with a placeholder like:
%
%   \fbox{\parbox{0.8\linewidth}{\centering
%     [Placeholder for appendix_H_alpha_distribution.png; to be generated
%     by additional_exp/ef21_psgd/measure_compressor.py]}}
%
% For the camera-ready submission, generate the actual figures by running
% the measurement script with the protocol in Section~\ref{app:ef21-powersgd:setup}.

% =============================================================================
% (6) ABSTRACT (OPTIONAL): mention the new appendix
% =============================================================================
%
% The current abstract's penultimate sentence reads:
%
%   "One systems effect --- the 6.3x reduction in HSDP all-reduce overhead from
%    compressed gradient sync --- is covered by neither framework and is
%    identified as the natural target for follow-up theory along EF21-Muon
%    lines adapted to PowerSGD-style compression."
%
% If the appendix is being included, optionally rephrase to:
%
%   "One systems effect --- the 6.3x reduction in HSDP all-reduce overhead from
%    compressed gradient sync --- is not covered by the two main-body pillars;
%    we extend the analysis in Appendix~\ref{app:ef21-powersgd} to cover this
%    case as well, by combining Pillar~2's inexact-oracle framing with an
%    EF21-Muon-style error-feedback recursion on a state-dependent PowerSGD
%    compressor."
%
% Keep the original phrasing if the appendix is being added as a separate
% follow-up note rather than a same-submission addition.

% =============================================================================
% Verification checklist
% =============================================================================
%
% After integration, verify:
%   [ ] No undefined references (\ref) errors during LaTeX compilation
%   [ ] No undefined citations (\cite) errors
%   [ ] Bibliography contains both new entries
%   [ ] Both figures resolve (either to real files or placeholders)
%   [ ] All math macros (\PowerSGD, \EFMuon) are defined
%   [ ] Appendix numbering continues correctly from existing appendices
%   [ ] The forward reference from Section~\ref{sec:conclusion} resolves
