// Compare the deployed INT8 predictions with the Fast labels, bypassing overrides.
#include "kana.cpp"
#include <iostream>
int main() {
    using namespace chibi;
    if (!verifyWeights()) return 1;
    Temp r;
    int n,b,x,y,all=0,pp=0,bb=0;
    while(std::cin>>n) {
        Mora m[Limit];int expected[Limit],edges[Limit];
        if(n<1||n>Limit)return 2;
        for(int j=0;j<n;j++) {
            if(!(std::cin>>b>>x>>y))return 3;
            m[j]={b/8,(b%8>=6?29:7)+b%8};
            expected[j]=x+1; edges[j]=y;
        }
        predict(m,n,r);
        for(int j=0;j<n;j++) {
            pp+=m[j].level==expected[j];bb+=int(m[j].boundary==3)==edges[j];++all;
        }
    }
    std::cout << all << " moras, pitch " << double(pp)/all << ", boundary " << double(bb)/all << std::endl;
}
