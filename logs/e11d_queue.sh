while kill -0 3572593 2>/dev/null; do sleep 15; done
exec python -m bidir.discover3 sweep 30000 2 0,1 grow80,fix8,fix4
