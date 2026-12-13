"""Edge routing after refinement: detours that remove crossings, with one waypoint per edge.

search.py: the search for the detours (route); network.py: the network that tells the search which edges
to reroute and on which side (guided_route, load_router_net); train_net.py: training of that network.
"""
from routing.network import guided_route, load_router_net
from routing.search import route

__all__ = ["guided_route", "load_router_net", "route"]
