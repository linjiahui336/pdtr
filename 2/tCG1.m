%%截断共轭梯度法
function [break_case,s, hs] = tCG1(x, grad, hess, Delta)

%%参数初始化
n=length(x);
s = zeros(n,1);
r = grad;
p = -grad;
hp = hess(x,p);
epsilon = 1e-6;
iter_max = length(x);
break_case = 0;
%%迭代过程
for k = 1:iter_max
    epsilon = min(0.35,sqrt(norm(grad))*norm(grad));
if p'*hp <=0
    tau = (-p'*s + sqrt((p'*s)^2 + p'*p*(Delta^2 - s'*s)))/(p'*p);
    s = s + tau*p;
    
    t=norm(s,2);
    break_case = 1;
    break;
end 
    alpha = norm(r,2)^2/(p'*hp);
    s_old = s;
    s = s_old + alpha*p;

    if norm(s,2) > Delta
        tau = (-p'*s_old + sqrt((p'*s_old)^2 + p'*p*(Delta^2 - s_old'*s_old)))/(p'*p);
        s = s_old + tau*p;
        break_case = 2;
        break;
    end
    r_old = r;
    r = r_old + alpha*hp;
    if norm(r,2) < epsilon*norm(grad,2)
        break_case = 3;
        break;
    end
    beta = (r'*r)/(r_old'*r_old);
    p = -r + beta*p;
    hp = hess(x,p);
    
end
hs = hess(x,s);
end