function [B_next, keep_idx, row_norms] =proj_l20(B, s, tol)
%UPDATE_B Row-level s-sparse projection/update for matrix B.
%   B_next = B                          if ||B||_{2,0} <= s
%   B_next = \hat{B}^s (keep top-s rows) otherwise
%
% Inputs:
%   B   : (m x n) matrix
%   s   : integer, target number of nonzero rows to keep
%   tol : (optional) small threshold for "nonzero" (default 1e-12)
%
% Outputs:
%   B_next   : updated matrix
%   keep_idx : indices of kept rows (length <= s)
%   row_norms: l2 norm of each row of B

    if nargin < 3 || isempty(tol), tol = 1e-12; end

    row_norms = vecnorm(B, 2, 2);              % l2 norm per row
    nnz_rows  = sum(row_norms > tol);          % ||B||_{2,0}

    if nnz_rows <= s
        B_next   = B;
        keep_idx = find(row_norms > tol);
        return;
    end

    % select indices of top-s rows by l2 norm
    [~, ord] = sort(row_norms, 'descend');
    keep_idx = ord(1:min(s, numel(ord)));

    % construct \hat{B}^s by zeroing other rows
    B_next = zeros(size(B), 'like', B);
    B_next(keep_idx, :) = B(keep_idx, :);
end

