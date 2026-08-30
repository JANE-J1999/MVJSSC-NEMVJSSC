function [Z,iter] = NEMVJSSC(X,An,beta,lambda,rho,s,eta,tol,max_iter)
%NEMVJSSC
nView = length(X);
C = cell(1,nView);
Z = cell(1,nView);
E = cell(1,nView);
L = cell(1,nView);
% 初始化每个视图的 C
for v = 1:nView
    [D,N] = size(X{v});
    Z{v} = zeros(N,N);
    C{v} = zeros(N,N);
    E{v} = zeros(D,N);
    L{v} = zeros(D,N);
end



for iter = 1 : max_iter
    Ck = C;
    Ek = E;
    Zk = Z;
    chgZ=[];
  
    for v = 1:nView
        % === update C ===
        P = (beta/(beta+rho))*Zk{v} + (rho/(beta+rho))*Ck{v};
        C{v} = proj_l20(P,s);

        % === update E ===
        Tx = find( sum(abs(X{v}),1)>0 );
        XZ = X{v}(:,Tx)*An{v}(Tx,:)*Z{v};
        E{v} = prox_l12(2*(X{v} - XZ)+ rho * Ek{v}, lambda/(2+rho));

        % === update Z ===
        Txx = find( sum(abs(X{v}),2)>0 );
        XX  = An{v}'*X{v}(Txx,:)'*X{v}(Txx,:)*An{v};
        A   = 2*XX + (eta*(nView-1)+beta+rho)*eye(N);
        sumZ=zeros(N,N);
        for vv=1:nView
            if vv~=v
            sumZ=sumZ+Z{vv};
            end
        end
        AXX=An{v}'*X{v}(Txx,:)'*X{v}(Txx,:);
        % Z{v} = A\(2*AXX - 2*An{v}'*X{v}(Txx,:)'*E{v}(Txx,:)+beta*C{v} +eta*sumZ + eta*(nView-1)*rho*Zk{v});
        % Z{v} = Z{v} - diag(diag(Z{v}));
        P=2*AXX - 2*An{v}'*X{v}(Txx,:)'*E{v}(Txx,:)+beta*C{v} +eta*sumZ + eta*(nView-1)*rho*Zk{v};
         H=A\P;
         Ainv = A\eye(N);
         Z{v}=H-A\(diag(diag(H)./ diag( Ainv)));
        chgZ =[chgZ, norm(Zk{v}(:)-Z{v}(:))/norm(Zk{v}(:))];
       

    end
    
 
    if iter > 10
        if max(chgZ) < tol
            break;
        end
    end


end

end
