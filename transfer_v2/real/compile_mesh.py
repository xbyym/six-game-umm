"""Build a single immutable library used for all splits."""
from geometry import *
import crew,fittings,yard,quay
if __name__=='__main__':
 lib=Library()
 crew.crew(lib)
 fittings.props(lib)
 yard.warehouse(lib)
 quay.river(lib)
 lib.save(base/'compiled')
